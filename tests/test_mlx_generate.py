import concurrent.futures
import contextlib
import contextvars
import gc
import importlib
import importlib.util
import inspect
import pathlib
import sys
import threading
import types
import warnings
import weakref
from dataclasses import make_dataclass
import pytest

# Logic tests, but some cross into mlx.core and mlx_vlm, so off Apple Silicon they run against the torch-backed shim.
if importlib.util.find_spec("mlx") is None:
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()

from unsloth_zoo.mlx.generate import (  # noqa: E402
    GenerationDefaults, GenerationEvent, GenerationRequest, SamplingParams,
    _GENERATION_MODE_LOCK, _PendingResult, _PerRowSampler,
    _StopStringScanner, _TextBatchAdapter,
    _eos_stop_tokens, _new_detokenizer, _probe_sampler_api, _probe_text_api,
    _generation_cache_hygiene, _restore_training_flags,
    _validate_text_requests, generate_batch, generation_mode, stream_batch,
)


@pytest.fixture(autouse = True)
def _no_simulated_mlx_vlm_model_module_outlives_its_test():
    """A leftover mlx_vlm.models.* placeholder in sys.modules makes later probes see shims, not
    classes; skip the test under the shim or import through monkeypatch.setitem."""
    before = set(sys.modules)
    yield
    leaked = sorted(
        name
        for name in set(sys.modules) - before
        if name.startswith("mlx_vlm.models.") and "mlx_simulation" in type(sys.modules[name]).__module__ + str(
            getattr(sys.modules[name], "__file__", "") or getattr(sys.modules[name], "__spec__", "")
        )
    )
    for name in leaked:
        sys.modules.pop(name, None)
    assert not leaked, f"left simulated mlx-vlm modules in sys.modules: {leaked}"

class _CharDetokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.reset()
    def reset(self):
        self.offset = 0
        self.tokens = []
        self.text = ""
    def add_token(self, token):
        self.tokens.append(token)
        self.text = "".join(self.tokenizer.pieces[item] for item in self.tokens)
    def finalize(self):
        pass
    @property
    def last_segment(self):
        segment = self.text[self.offset:]
        self.offset = len(self.text)
        return segment

class _CharTokenizer:
    pieces = {1: "hello ", 2: "<ST", 3: "OP>", 4: "tailSTOPsuffix"}
    @property
    def detokenizer(self):
        return _CharDetokenizer(self)
    def decode(self, tokens):
        return "".join(self.pieces[item] for item in tokens)
    def encode(self, text, **kwargs):
        return [0] * len(text)

class _TableTokenizer:
    def __init__(self, pieces, clean=False):
        self.pieces, self.clean_up_tokenization_spaces = pieces, clean
    def decode(self, tokens):
        return self.pieces.get(tuple(tokens), "")
def test_stop_scanner_trims_to_token_boundary():
    tokenizer = _CharTokenizer()
    pending = _PendingResult(
        _new_detokenizer(tokenizer),
        _StopStringScanner(("<STOP>", "STOP")),
    )
    assert pending.append(tokenizer, 1, -0.1) is False
    assert pending.append(tokenizer, 2, -0.2) is False
    assert pending.append(tokenizer, 3, -0.3) is True
    result = pending.result(tokenizer)
    assert (result.token_ids, result.logprobs, result.text) == ([1], [-0.1], "hello ")
    assert (result.finish_reason, result.stop_match) == ("stop_string", "<STOP>")
    mid_token = _PendingResult(
        _new_detokenizer(tokenizer),
        _StopStringScanner(("STOP",)),
    )
    assert mid_token.append(tokenizer, 4, -0.4) is True
    assert mid_token.result(tokenizer).token_ids == []
    canonical = _TableTokenizer({(1,): " hello", (2,): "\ufffd", (2, 3): "¡STOP"})
    leading = _PendingResult(_new_detokenizer(canonical), _StopStringScanner((" hello",)))
    assert leading.append(canonical, 1, -0.1) is True
    assert leading.result(canonical).token_ids == []

@pytest.mark.parametrize(
    "generation_request,error",
    [
        (GenerationRequest(), "exactly one"),
        (GenerationRequest(prompt="x", prompt_token_ids=[1]), "exactly one"),
        (GenerationRequest(prompt_token_ids=[]), "must not be empty"),
        (GenerationRequest(prompt=""), "must not be empty"),
        (GenerationRequest(prompt="x", image=object()), "text prompts only"),
        (GenerationRequest(prompt="x", vision_inputs={}), "text prompts only"),
        (GenerationRequest(prompt="x", max_tokens=0), "must be positive"),
    ],
)
def test_request_invariants(generation_request, error):
    with pytest.raises((TypeError, ValueError), match=error):
        _validate_text_requests([generation_request], GenerationDefaults())

def test_one_shot_prompt_ids_are_normalized_during_validation():
    validated = _validate_text_requests([GenerationRequest(prompt_token_ids=iter((11, 12)))], GenerationDefaults())  # noqa: E501
    assert validated[0].prompt_token_ids == (11, 12)

def test_text_api_probe_accepts_supported_shape_and_names_gap_on_mismatch():
    Response = make_dataclass(
        "Response",
        # make_dataclass evaluates these, so no PEP 604 union: the package supports 3.9.
        [("uid", int), ("token", int), ("logprobs", object), ("finish_reason", object)],
    )
    GenerationBatch = type("GenerationBatch", (), {"Response": Response})
    class BatchGenerator:
        def __init__(self, model, max_tokens=1, stop_tokens=None,
                     prefill_batch_size=8, completion_batch_size=32, max_kv_size=None):
            pass
        def insert(self, prompts, max_tokens=None, samplers=None,
                   logits_processors=None):
            pass
        def next_generated(self):
            pass
        def remove(self, uids):
            pass
        def close(self):
            pass
    module = type(
        "PinnedShape", (), {"BatchGenerator": BatchGenerator, "GenerationBatch": GenerationBatch}
    )
    _probe_text_api(module)
    signature = inspect.signature(BatchGenerator)
    for name in ("prefill_batch_size", "completion_batch_size", "max_kv_size"):
        BatchGenerator.__signature__ = signature.replace(
            parameters=[item for item in signature.parameters.values() if item.name != name])
        with pytest.raises(RuntimeError, match=rf"constructor missing {name}"):
            _probe_text_api(module)
    del BatchGenerator.__signature__
    del BatchGenerator.remove
    with pytest.raises(RuntimeError, match=r"remove missing"):
        _probe_text_api(module)
    with pytest.raises(RuntimeError, match=r"make_sampler missing min_p"):
        _probe_sampler_api(type("Sample", (), {"make_sampler": lambda temp: None}))
    assert _eos_stop_tokens(types.SimpleNamespace(eos_token_ids={2, None})) == [[2]]


def test_a_batch_generators_model_scopes_each_forward_by_its_tokens_per_row():
    from unsloth_zoo.mlx import generate, inference

    seen = []
    vetoed = lambda result: lambda *args, **kwargs: seen.append(inference._ONE_TOKEN_FORWARD.get()) or result

    class Language:
        make_cache = lambda self: "cache"
        language_model = property(lambda self: self)
        __call__, fused_greedy_decode, speculative_argmax_from_hidden = vetoed("logits"), vetoed("tokens"), vetoed("argmax")

    model = generate._ForwardWidth(Language())
    rows = lambda width: types.SimpleNamespace(shape = (32, width))
    assert model(rows(1), cache = None) == "logits"
    model(rows(7), cache = None)
    model(rows(0), inputs_embeds = rows(1))   # image features spliced in: more positions than ids
    assert model.fused_greedy_decode(rows(1), cache = None) == "tokens"
    assert model.speculative_argmax_from_hidden(rows(1)) == "argmax"
    assert seen == [True, False, True, True, True] and model.make_cache() == "cache"
    assert getattr(model, "language_model", model) is model

    class Generator:
        def __init__(self, model, **kwargs):
            self.model = model

    adapter = object.__new__(_TextBatchAdapter)
    adapter.model, adapter.batch_generator_type = Language(), Generator
    adapter.defaults = GenerationDefaults(stop_token_ids = [2], logits_warp = lambda logits: vetoed(logits)())
    seen.clear()
    generate._TextBatchSession(adapter).generator.model(rows(1))
    assert seen == [True, False]


def test_falsey_defaults_are_not_silently_replaced(monkeypatch):
    with pytest.raises(TypeError, match="defaults"):
        generate_batch(object(), None, [], defaults={})
    from unsloth_zoo.mlx.generate import _validate_text_requests
    for name in ("kv_bits", "kv_group_size", "kv_quant_scheme", "quantized_kv_start"):
        value = "affine" if name == "kv_quant_scheme" else 4
        with pytest.raises(ValueError, match=rf"{name} are not forwarded by this engine"):
            _validate_text_requests([GenerationRequest(prompt="a")],
                                    GenerationDefaults(**{name: value}))
    for name in ("prefill_batch_size", "completion_batch_size", "max_kv_size"):
        for value in (-1, 0, True, 1.5):
            with pytest.raises((TypeError, ValueError), match=name):
                GenerationDefaults(**{name: value})
    calls = []
    def clear():
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("clear")
    monkeypatch.setattr("mlx.core.clear_cache", clear)
    with pytest.warns(RuntimeWarning, match="clear_cache"), pytest.raises(ValueError, match="body"):
        with _generation_cache_hygiene():
            raise ValueError("body")

def _record_cache_calls(monkeypatch):
    for name in (
        "mlx_lm.generate", "mlx_vlm.generate", "mlx_vlm.generate.dispatch",
        "mlx_vlm.generate.ar", "mlx_vlm.speculative.common",
    ):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace())
    events = []
    monkeypatch.setattr(
        "mlx.core.synchronize",
        # `is None`: a falsey stream labelled "default" would hide an over-drain.
        lambda stream=None: events.append(
            f"synchronize:{'default' if stream is None else stream}"
        ),
    )
    monkeypatch.setattr("mlx.core.clear_cache", lambda: events.append("clear_cache"))
    return events

def test_both_cache_clears_drain_gpu_work_first(monkeypatch):
    events = _record_cache_calls(monkeypatch)
    with _generation_cache_hygiene():
        events.append("body")
    assert events == [
        "synchronize:default", "clear_cache", "body", "synchronize:default", "clear_cache",
    ]

def test_the_generation_stream_is_drained_not_just_the_default_one(monkeypatch):
    events = _record_cache_calls(monkeypatch)
    for name in ("mlx_lm.generate", "mlx_vlm.generate.dispatch"):
        monkeypatch.setitem(
            sys.modules, name,
            types.SimpleNamespace(generation_stream=f"stream<{name}>"),
        )

    with _generation_cache_hygiene():
        pass

    assert events.count("synchronize:stream<mlx_lm.generate>") == 2
    assert events.count("synchronize:stream<mlx_vlm.generate.dispatch>") == 2
    assert events.index("synchronize:stream<mlx_lm.generate>") < events.index("clear_cache")

def _fake_stream_module(monkeypatch, name, stream):
    monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(generation_stream=stream))

def test_the_speculative_decoding_stream_is_drained_too(monkeypatch):
    # Created on import and never routed through wired_limit: nothing else drains it.
    events = _record_cache_calls(monkeypatch)
    _fake_stream_module(monkeypatch, "mlx_vlm.speculative.common", "stream<speculative>")

    with _generation_cache_hygiene():
        pass

    assert events.count("synchronize:stream<speculative>") == 2

def test_one_stream_shared_by_several_modules_is_drained_once(monkeypatch):
    # 0.6.x re-exports one stream from every candidate name, so identity decides.
    events = _record_cache_calls(monkeypatch)
    shared = "stream<shared>"
    for name in ("mlx_vlm.generate", "mlx_vlm.generate.dispatch", "mlx_vlm.generate.ar"):
        _fake_stream_module(monkeypatch, name, shared)

    with _generation_cache_hygiene():
        pass

    assert events.count("synchronize:stream<shared>") == 2

def test_a_stream_that_cannot_be_drained_does_not_stop_the_clear(monkeypatch):
    # A plain mx.new_stream (the mlx-vlm pin floor) raises off its creating thread.
    events = _record_cache_calls(monkeypatch)
    def synchronize(stream=None):
        if stream == "stream<foreign>":
            raise RuntimeError("There is no Stream(gpu, 0) in current thread")
        events.append(f"synchronize:{'default' if stream is None else stream}")
    monkeypatch.setattr("mlx.core.synchronize", synchronize)
    _fake_stream_module(monkeypatch, "mlx_lm.generate", "stream<foreign>")

    with _generation_cache_hygiene():
        events.append("body")

    assert events == [
        "synchronize:default", "clear_cache", "body", "synchronize:default", "clear_cache",
    ]

def test_a_module_getattr_that_raises_does_not_stop_the_clear(monkeypatch):
    events = _record_cache_calls(monkeypatch)
    module = types.ModuleType("mlx_vlm.generate")
    def module_getattr(name):
        raise RuntimeError(f"lazy attribute {name} exploded")
    module.__getattr__ = module_getattr
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate", module)

    with _generation_cache_hygiene():
        events.append("body")

    assert events == [
        "synchronize:default", "clear_cache", "body", "synchronize:default", "clear_cache",
    ]

def test_the_exit_clear_still_drains_when_the_body_raised(monkeypatch):
    events = _record_cache_calls(monkeypatch)
    with pytest.raises(ValueError, match="body"):
        with _generation_cache_hygiene():
            raise ValueError("body")
    assert events == [
        "synchronize:default", "clear_cache", "synchronize:default", "clear_cache",
    ]

def test_training_flag_restore_attempts_every_module():
    class Module:
        def __init__(self, fails=False):
            self.training, self.fails = False, fails
        def _set_training_mode(self, mode):
            self.training = mode
            if self.fails:
                raise RuntimeError("module restore failed")

    first, later = Module(True), Module()
    with pytest.raises(RuntimeError, match="module restore failed"):
        _restore_training_flags([(first, True), (later, True)])
    assert later.training is True

def test_adapter_removes_stop_matches_and_closes_on_failure():
    class Generator:
        instances, fail, eos, close_fail = [], False, False, False
        def __init__(self, *_args, **_kwargs):
            self.removed, self.closed, self.kwargs = [], False, _kwargs
            self.instances.append(self)
        def insert(self, *_args, **_kwargs):
            return [7]
        def next_generated(self):
            if self.fail:
                raise RuntimeError("event failure")
            def event(token):
                return types.SimpleNamespace(
                    uid=7, token=token, logprobs=[-9.0, -0.1, -0.2, -0.3],
                    finish_reason=None,
                )
            if self.eos:
                terminal = event(3)
                terminal.finish_reason = "stop"
                return [event(1), terminal]
            return [event(1), event(2), event(3)]
        def remove(self, uids):
            self.removed.extend(uids)
        def close(self):
            self.closed = True
            if self.close_fail:
                raise RuntimeError("close failure")

    tokenizer, adapter = _CharTokenizer(), object.__new__(_TextBatchAdapter)
    tokenizer.eos_token_ids = ()
    adapter.model, adapter.tokenizer = object(), tokenizer
    adapter.defaults = GenerationDefaults(stop_strings=("<STOP>",), prefill_batch_size=2, completion_batch_size=3, max_kv_size=16, prefill_step_size=8192)
    adapter.batch_generator_type = Generator
    adapter.make_sampler = lambda **_kwargs: None
    result = _results(adapter.stream([GenerationRequest(prompt_token_ids=[9])]))[0]
    assert result.token_ids == [1] and Generator.instances[-1].removed == [7]
    assert tuple(Generator.instances[-1].kwargs[name] for name in ("prefill_batch_size", "completion_batch_size", "max_kv_size", "prefill_step_size")) == (2, 3, 16, 8192)
    assert Generator.instances[-1].closed is True
    Generator.eos = True
    eos = _results(adapter.stream([GenerationRequest(prompt_token_ids=[9])]))[0]
    assert eos.token_ids == [1] and eos.finish_reason == "stop"
    tokenizer.eos_token_ids = (2, 3)
    for chosen, stops in ((None, [[2], [3]]), ([5, 6, 5], [[5], [6]])):
        adapter.defaults = GenerationDefaults(stop_token_ids=chosen)
        _results(adapter.stream([GenerationRequest(prompt_token_ids=[9])]))
        assert Generator.instances[-1].kwargs["stop_tokens"] == stops
        assert "prefill_step_size" not in Generator.instances[-1].kwargs  # the runtime's own step
    assert GenerationDefaults(256, SamplingParams(), (), 2, 3, 16).max_kv_size == 16
    for bad in ([True], [-1], [1.5]):
        with pytest.raises(ValueError, match="non-negative integer"):
            GenerationDefaults(stop_token_ids=bad)
    Generator.eos = False
    Generator.fail = True
    Generator.close_fail = True
    with pytest.warns(RuntimeWarning, match=r"close\(\) failed"):
        with pytest.raises(RuntimeError, match="event failure"):
            _results(adapter.stream([GenerationRequest(prompt_token_ids=[9])]))
    assert Generator.instances[-1].closed is True

@pytest.mark.parametrize("finish", ["stop", "length"])
def test_token_ids_only_rows_skip_text_and_host_reads_and_keep_logprobs_on_device(monkeypatch, finish):
    import mlx.core as mx
    from unsloth_zoo.mlx import generate as engine
    class Generator(_OpenBatchGenerator):
        def next_generated(self):
            events = super().next_generated()
            for event in events:
                event.token, event.logprobs = self.steps, mx.array([-0.05 if self.steps == event.uid - 100 == 1 else -9.0 - self.steps, -0.1, -0.2, -0.3]) * (event.uid - 100)
                event.finish_reason = event.finish_reason and finish
            return events
    def rows(**defaults):
        adapter = object.__new__(_TextBatchAdapter)
        adapter.model, adapter.tokenizer, adapter.batch_generator_type = object(), _CharTokenizer(), Generator
        adapter.defaults, adapter.make_sampler = GenerationDefaults(**defaults), lambda **_kwargs: None
        return _results(adapter.stream([GenerationRequest(prompt_token_ids=[9], max_tokens=3)] * 3))

    plain = rows()
    monkeypatch.setattr(engine, "_sampled_logprob", lambda _: pytest.fail("read on the host"))
    monkeypatch.setattr(_CharTokenizer, "detokenizer", property(lambda _: pytest.fail("detokenized")))
    ids_only = rows(token_ids_only=True, logprob_arrays=True)
    for scale, (ids, text) in enumerate(zip(ids_only, plain), 1):  # each row its own log-probs, a stopping id's too
        assert (ids.token_ids, ids.text, ids.logprobs, len(text.logprobs), ids.logprob_array.tolist(), ids.logprob_head) == (text.token_ids, "", [], 3 - (finish == "stop"), pytest.approx([-0.1 * scale, -0.2 * scale, -0.3 * scale]), None)  # noqa: E501
    with pytest.raises(ValueError, match="token_ids_only"): GenerationDefaults(token_ids_only=True, stop_strings=("x",))  # noqa: E701
    if importlib.import_module("mlx_simulation").mlx_is_simulated():  # the shim leaves argpartition out; a sort is one
        monkeypatch.setattr(mx, "argpartition", lambda a, kth, axis: mx.argsort(a, axis=axis), raising=False)
    for k in (2, 6):  # each row's and step's own best k; past the vocabulary, -1 / -inf
        for scale, (head, row) in enumerate(zip(rows(token_ids_only=True, logprob_arrays=True, logprob_top_k=k), ids_only), 1):
            ids = [[-1, -1, 0, 1, 2, 3]] * 3 if k == 6 else [[0, 1] if scale == 1 else [1, 2], [1, 2], [1, 2]]
            values = [{-1: -float("inf"), 0: (-0.05 if step == scale == 1 else -9.0 - step) * scale, 1: -0.1 * scale, 2: -0.2 * scale, 3: -0.3 * scale} for step in (1, 2, 3)]
            pairs = [sorted(zip(*token)) for token in zip(head.logprob_head[0].tolist(), head.logprob_head[1].tolist())]
            assert (head.token_ids, head.logprob_array.tolist(), pairs) == (row.token_ids, pytest.approx(row.logprob_array.tolist()), [[(i, pytest.approx(value[i])) for i in step] for step, value in zip(ids, values)])  # each log-prob's own step, a stopping id's too  # noqa: E501
    with pytest.raises(ValueError, match="needs logprob_arrays"): GenerationDefaults(logprob_top_k=2)  # noqa: E701
    with pytest.raises(TypeError, match="logprob_top_k"): GenerationDefaults(logprob_top_k=None)  # noqa: E701


def test_metal_limit_snapshots_leave_a_held_wired_limit_alone(monkeypatch):
    import mlx.core as mx
    from unsloth_zoo.mlx import generate as generate_module

    limits, sets = {"memory": 7, "cache": 5, "wired": 3}, []

    def setter(name):
        def set_limit(value):
            sets.append((name, value))
            previous, limits[name] = limits[name], value
            return previous
        return set_limit

    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(generate_module, "_METAL_LIMIT_PROBES", {})
    for name in limits:
        monkeypatch.setattr(mx, f"set_{name}_limit", setter(name))
    assert generate_module._snapshot_metal_limits() == {"memory": 7, "cache": 5, "wired": 3}
    sets.clear()
    limits["cache"] = 6
    assert generate_module._snapshot_metal_limits() == {"memory": 7, "cache": 6, "wired": 3}
    assert sets == [("memory", 7), ("cache", 5), ("cache", 6), ("wired", 3)] and limits["cache"] == 6
    sets.clear()
    generate_module._snapshot_metal_limits()
    assert sets == [("memory", 7), ("cache", 6), ("wired", 3)]


def test_draw_filter_draws_from_the_filtered_row_on_every_sampler_route(monkeypatch):
    import mlx.core as mx, unsloth_zoo.mlx.generate as engine  # noqa: E401
    drawn, argmax = [], lambda logprobs: mx.argmax(logprobs, axis=-1)
    Generator = type("Generator", (_OpenBatchGenerator,), {"insert": lambda self, prompts, max_tokens=None, samplers=None, logits_processors=None: drawn.extend(samplers) or _OpenBatchGenerator.insert(self, prompts, max_tokens),
                                                     "next_generated": lambda self: [setattr(event, "logprobs", mx.array(event.logprobs)) or event for event in _OpenBatchGenerator.next_generated(self)]})  # noqa: E501
    monkeypatch.setattr(engine, "_BatchedDraws", type("Shared", (), {"serves": staticmethod(lambda _: True), "__init__": lambda self, _: None, "register": lambda *_: None, "release": lambda *_: None, "__call__": lambda self, logprobs: argmax(logprobs)}))  # noqa: E501
    for batched, params in ((True, SamplingParams(temperature=1.0, seed=1)), (False, SamplingParams(temperature=0.0, seed=1)), (False, SamplingParams())):  # shared, seeded, make_sampler  # noqa: E501
        adapter = object.__new__(_TextBatchAdapter)
        adapter.model, adapter.tokenizer, adapter.batch_generator_type, adapter.make_sampler, adapter.sample_utils = object(), _CharTokenizer(), Generator, lambda **_: argmax, None  # noqa: E501
        adapter.defaults = GenerationDefaults(token_ids_only=True, logprob_arrays=True, batched_draws=batched, draw_filter=lambda logprobs: mx.where(mx.arange(4) == 0, -mx.inf, logprobs))  # noqa: E501
        _results(adapter.stream([GenerationRequest(prompt_token_ids=[9], sampling=params)] * (1 + batched)))
    assert drawn[0] is drawn[1] and [sampler(mx.array([[0.0, -1.0, -2.0, -3.0]])).item() for sampler in drawn] == [1] * 4 and pytest.raises(ValueError, GenerationDefaults, draw_filter=argmax) and pytest.raises(TypeError, GenerationDefaults, logprob_arrays=True, draw_filter=1)  # noqa: E501


def test_generation_mode_releases_lock_when_limit_restore_raises(monkeypatch):
    model = types.SimpleNamespace(training=True)
    model.named_modules = lambda: [("", model)]
    model.eval = lambda: setattr(model, "training", False)

    # Patch the loaded module: a string target reimports unsloth_zoo, whose install guard fires on a CPU checkout without the unsloth package.
    from unsloth_zoo.mlx import generate as generate_module
    monkeypatch.setattr(generate_module, "_snapshot_metal_limits", lambda: {"memory": 1})
    monkeypatch.setattr(
        generate_module,
        "_restore_metal_limits",
        lambda _snapshot: (_ for _ in ()).throw(RuntimeError("restore failed")),
    )
    with pytest.raises(RuntimeError, match="restore failed"):
        with generation_mode(model):
            pass
    def acquire_elsewhere():
        acquired = _GENERATION_MODE_LOCK.acquire(timeout=1)
        if acquired:
            _GENERATION_MODE_LOCK.release()
        return acquired
    with concurrent.futures.ThreadPoolExecutor() as executor:
        assert executor.submit(acquire_elsewhere).result()
    assert model.training is True

def test_fast_generate_binds_text_and_vision_models_and_maps_shared_controls(monkeypatch):
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx.loader import _patch_mlx_saving
    captured, expected = {}, [object()]
    def fake_generate(model, tokenizer, requests, *, defaults):
        captured.update(model=model, tokenizer=tokenizer, requests=requests, defaults=defaults)
        return expected
    monkeypatch.setattr(generate_module, "generate_batch", fake_generate)
    tokenizer, model = object(), types.SimpleNamespace(_is_vlm_model=False)
    _patch_mlx_saving(model, tokenizer)
    result = model.fast_generate(
        ("one", "two"), max_tokens=7, temperature=0.5,
        prefill_batch_size=2, completion_batch_size=3, max_kv_size=32,
    )
    assert result is expected
    assert [request.prompt for request in captured["requests"]] == ["one", "two"]
    assert (captured["defaults"].max_tokens, captured["defaults"].sampling.temperature) == (7, 0.5)
    assert (captured["defaults"].prefill_batch_size, captured["defaults"].completion_batch_size, captured["defaults"].max_kv_size) == (2, 3, 32)
    with pytest.raises(TypeError, match="every fast_generate prompt"):
        model.fast_generate(["valid", 3])
    # A vLLM prompt dict iterates to its keys, so it must be refused by type.
    with pytest.raises(TypeError, match="not vLLM prompt dicts"):
        model.fast_generate({"prompt": "hi", "multi_modal_data": {}})
    # KV-cache quantisation is never forwarded, so it is not a parameter.
    for control in ("kv_bits", "kv_group_size"):
        with pytest.raises(TypeError):
            model.fast_generate(["one"], **{control: 4})
    vlm = types.SimpleNamespace(_is_vlm_model=True)
    _patch_mlx_saving(vlm, tokenizer)
    assert vlm.fast_generate(["look"]) is expected
    assert vlm.fast_generate(["look"]) is expected


@contextlib.contextmanager
def _entry_ctx(order):
    order.append("wired")
    yield


@contextlib.contextmanager
def _wired_ctx(order):
    order.append("held")
    try:
        yield
    finally:
        order.append("released")


def _vlm_stub(*, events):
    """BatchGenerator stand-in: GenerationBatch.Response carries a scalar token_logprob."""
    class _Response:
        __dataclass_fields__ = dict.fromkeys(("uid", "token", "finish_reason", "token_logprob"))
        def __init__(self, uid, token, finish_reason):
            self.uid, self.token, self.finish_reason = uid, token, finish_reason
            self.token_logprob, self.top_logprobs = -token / 2, [(token, -token / 2)]
    class Generator:
        GenerationBatch = types.SimpleNamespace(Response=_Response)
        def __init__(self, model, processor, **kwargs):
            self._prompt_batch = None
            self._generation_batch = []
            self._unprocessed_sequences = []
            self._polls = 0
        def insert(self, prompts, max_tokens, prompt_kwargs=None):
            return list(range(len(prompts)))
        @property
        def has_work(self):
            return self._polls < len(events)
        def remove(self, uid):
            pass
        def next(self):
            batch = events[self._polls] if self._polls < len(events) else []
            self._polls += 1
            return [], [_Response(*item) for item in batch]
        def close(self):
            pass
    return Generator


def _sample_with_positions(**_):
    pass


class _RowAwareBatch:
    def generate(self):
        return _sample_with_positions(row_ids=[0], positions=[0])
    _step = generate


class _RowBlindBatch:
    def generate(self):
        return None


def test_inverted_batch_sizes_are_rejected_for_vision_but_kept_for_text():
    # Vision refuses an inverted pair rather than hang; mlx-lm normalizes it.
    from unsloth_zoo.mlx.generate import _validate_text_requests, _validate_vlm_requests
    inverted = GenerationDefaults(prefill_batch_size=16, completion_batch_size=8)  # noqa: E501
    with pytest.raises(ValueError, match="must not exceed completion_batch_size"):
        _validate_vlm_requests([GenerationRequest(prompt="a")], inverted)
    assert _validate_text_requests([GenerationRequest(prompt="a")], inverted)


def test_vlm_requests_accept_stop_strings():
    # Reinstating the old blanket rejection left every _drive-level test green.
    from unsloth_zoo.mlx.generate import _validate_vlm_requests
    assert _validate_vlm_requests([GenerationRequest(prompt="a")],
                                  GenerationDefaults(stop_strings=("STOP",)))


def test_vlm_requests_reject_token_ids_with_media_and_unsupported_controls():
    from unsloth_zoo.mlx.generate import _validate_vlm_requests
    assert _validate_vlm_requests([GenerationRequest(prompt_token_ids=iter((1, 2)))], GenerationDefaults())[0].prompt_token_ids == (1, 2)  # noqa: E501
    cases = ((GenerationRequest(prompt_token_ids=[1], image="i.png"), GenerationDefaults(), "token ids with media"),
        (GenerationRequest(prompt="a", prompt_token_ids=[1]), GenerationDefaults(), "exactly one"),
        (GenerationRequest(prompt_token_ids=[1], vision_inputs={}), GenerationDefaults(), "generate_batch or stream_batch only"),
        (GenerationRequest(prompt="a", vision_inputs={}), GenerationDefaults(), "given as prompt_token_ids"),
        (GenerationRequest(prompt=""), GenerationDefaults(), "must not be empty"),
        (GenerationRequest(prompt="a"), GenerationDefaults(max_kv_size=64), "max_kv_size is not supported"),
        # Settings that mlx-vlm would drop rather than apply are refused: an inert start or bogus scheme, a group size
        # on a turboquant cache, an explicit scheme that fractional bits override.
        *((GenerationRequest(prompt="a"), GenerationDefaults(**kw), f"{name} would be dropped")
          for kw, name in (({"kv_bits": 4, "quantized_kv_start": 100}, "quantized_kv_start"), ({"kv_bits": 4, "kv_quant_scheme": "bogus"}, "kv_quant_scheme"), ({"kv_bits": 4, "kv_quant_scheme": "turboquant", "kv_group_size": 32}, "kv_group_size"), ({"kv_bits": 4.5, "kv_quant_scheme": "uniform"}, "kv_quant_scheme"))))  # noqa: E501
    for request, defaults, message in cases:
        with pytest.raises(ValueError, match=message):
            _validate_vlm_requests([request], defaults)
    # Forwarded, not refused: mlx-vlm's cache builder applies these.
    accepted = ({"kv_group_size": 32}, {"kv_quant_scheme": "uniform"}, {"kv_quant_scheme": "turboquant"}, {"kv_bits": 4.5}, {"kv_bits": 4.5, "quantized_kv_start": 9})  # noqa: E501
    assert all(_validate_vlm_requests([GenerationRequest(prompt="a")], GenerationDefaults(**{"kv_bits": 4, **kw})) for kw in accepted)  # noqa: E501
    # Path images normalize to str once: mlx-vlm's loader opens only str, and grouping and preprocessing must see the same value.
    assert _validate_vlm_requests([GenerationRequest(prompt="a", image=pathlib.Path("/tmp/i.png"))], GenerationDefaults())[0].image == "/tmp/i.png"  # noqa: E501
    # A prepared prompt (generate_batch / stream_batch) groups only with rows its vision inputs concatenate with.
    import numpy as np
    from dataclasses import replace
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter, _stream_batch
    prepared = GenerationRequest(prompt_token_ids=[1, 2], vision_inputs={"pixel_values": np.zeros((2, 3))})
    assert _validate_vlm_requests([prepared], GenerationDefaults(), prepared=True)[0].prompt_token_ids == (1, 2)
    for request, message in ((replace(prepared, image="i.png"), "token ids with media"), (replace(prepared, vision_inputs={"input_ids": 1}), "other than input_ids")):
        with pytest.raises(ValueError, match=message):
            _validate_vlm_requests([request], GenerationDefaults(), prepared=True)
    adapter = types.SimpleNamespace()
    key = lambda **change: _VLMBatchAdapter._group_key(adapter, replace(prepared, **change))
    assert key() == key(vision_inputs={"pixel_values": np.ones((2, 3))}) != key(vision_inputs={"pixel_values": np.ones((4, 3))})
    assert key() != key(prompt_token_ids=(1, 2, 3))
    assert key() not in (key(vision_inputs={"images": np.zeros((2, 3))}), key(vision_inputs={"pixel_values": np.zeros((2, 3), np.float16)}))
    assert key(vision_inputs={"token": 9}) == key(vision_inputs={"token": np.int64(9)}) != key(vision_inputs={"token": 8})
    listed = [replace(prepared, vision_inputs={"grid": [(1,)]}) for _ in range(2)]
    assert len({_VLMBatchAdapter._group_key(adapter, request) for request in listed}) == 2
    with pytest.raises(ValueError, match="no vision path"):
        list(_stream_batch(types.SimpleNamespace(_is_vlm_model=True, language_model=None, _unsloth_supports_images=False), object(), [prepared]))  # noqa: E501
    with pytest.raises(TypeError, match="model with eval"):
        list(_stream_batch(types.SimpleNamespace(_is_vlm_model=True, language_model=None, _unsloth_supports_images=False), object(), [replace(prepared, vision_inputs={"mm_token_type_ids": np.zeros((1, 2)), "pixel_values": None})]))  # noqa: E501


def test_a_prompt_cache_state_is_taken_only_by_a_vision_stream_row():
    from unsloth_zoo.mlx.generate import _stream_batch, _validate_text_requests
    with pytest.raises(TypeError, match="open\\(\\) and checkpoint\\(\\)"):
        GenerationRequest(prompt="a", prompt_cache_state=object())
    state = types.SimpleNamespace(open=lambda ids: ([], ()), checkpoint=lambda n, cache: None)
    with pytest.raises(ValueError, match="only a vision BatchStream row"):
        _validate_text_requests([GenerationRequest(prompt="a", prompt_cache_state=state)], GenerationDefaults())
    vlm = types.SimpleNamespace(_is_vlm_model=True, language_model=None)
    with pytest.raises(ValueError, match="taken only by a BatchStream row"):
        list(_stream_batch(vlm, object(), [GenerationRequest(prompt="a", prompt_cache_state=state)]))


def test_vision_text_engine_is_the_language_model_only_for_verified_types_with_position_only_ropes():
    from unsloth_zoo.mlx import generate as engine
    assert engine._LanguageModelLogits(lambda *_, **__: types.SimpleNamespace(logits=7))() == 7
    for model_type, rope, routed in (("gemma4", "RoPE", True), ("gemma4", "ProportionalRoPE", True), ("jina_vlm", "RoPE", False),
                                     ("qwen3_5", "Qwen3_5RotaryEmbedding", True), ("gemma4", "SuScaledRoPE", False),
                                     ("gemma4", "DynamicNTKScalingRoPE", False), ("gemma4", "DynamicRotaryEmbedding", False)):
        language = types.SimpleNamespace(named_modules=lambda rope=rope: [("rope", type(rope, (), {})())])
        config = {"model_type": model_type} if rope == "RoPE" else types.SimpleNamespace(model_type=model_type)
        assert (engine.text_engine_model(types.SimpleNamespace(_is_vlm_model=True, language_model=language, config=config)) is not None) == routed


def test_a_text_row_hears_each_prompt_chunk_past_what_it_did_not_hear_prefilled(monkeypatch):
    from unsloth_zoo.mlx.generate import _PromptProgress
    with pytest.raises(TypeError, match="must be callable"):
        GenerationRequest(prompt="a", prompt_progress=object())

    class Generator(_OpenBatchGenerator):  # mlx-lm: chunks of 2 over all but the last token, then the split
        def insert(self, prompts, max_tokens=None, samplers=None, logits_processors=None, caches=None, all_tokens=None):
            uids = super().insert(prompts, max_tokens, samplers, logits_processors)
            self.prompts = {**getattr(self, "prompts", {}), **{uid: [0, len(ids)] for uid, ids in zip(uids, prompts)}}
            return uids

        def next(self):
            prompting = []
            for uid, seen in self.prompts.items():
                if seen[0] < seen[1]:
                    seen[0] = min(seen[0] + 2, seen[1] - 1) if seen[0] < seen[1] - 1 else seen[1]
                    prompting.append(types.SimpleNamespace(uid=uid, progress=tuple(seen)))
            return (prompting, []) if prompting else ([], self.next_generated())

    heard = {}
    tell = lambda name: lambda *counts: heard.setdefault(name, []).append(counts)
    stream = _open_stream(monkeypatch, generator_type=Generator, max_tokens=2)
    with contextlib.closing(stream):
        session = stream._session
        stream.add(GenerationRequest(prompt_token_ids=[9] * 6))
        assert session._next_generated() and session.generator.steps == 1
        stream.add(GenerationRequest(prompt_token_ids=[9] * 6, prompt_progress=tell("cold")))
        session.add(GenerationRequest(prompt_token_ids=[9], prompt_progress=tell("cached")), ([9], [1, 2, 3], None))
        prefilled = _PromptProgress(tell("prefilled"))
        prefilled(2, 4, 0)
        session.add(GenerationRequest(prompt_token_ids=[9], prompt_progress=print), ([9], [1, 2, 3], None), prefilled)
        refused = []

        def reenter(*_):
            for change in (lambda: stream.add(GenerationRequest(prompt_token_ids=[9])), stream.close):
                with pytest.raises(RuntimeError) as caught:
                    change()
                refused.append(str(caught.value))
            1 / 0
        stream.add(GenerationRequest(prompt_token_ids=[9] * 3, prompt_progress=reenter))
        with pytest.warns(UserWarning, match="ZeroDivisionError"):
            assert [event.index for event in stream.step()] == [0, 1, 2, 3, 4]
        assert not session._progress and refused == ["A prompt_progress callback cannot change the BatchStream reporting to it."] * 2
        while stream.rows_in_flight:
            stream.step()
    assert heard == {
        "cold": [(2, 6, 0), (4, 6, 0), (5, 6, 0), (6, 6, 0)],
        "cached": [(1, 1, 3)],
        "prefilled": [(2, 4, 0), (4, 4, 0)],
    }
    from unsloth_zoo.mlx.generate import _queued_row_prefill, _report_row_prefill
    batch = types.SimpleNamespace(uids=[3, 5, 7], prompt_cache=[], _unsloth_prefilled=4, _unsloth_columns=9,
                                  _unsloth_reported=0, _unsloth_cached=2)
    rows = {uid: _PromptProgress(tell(uid)) for uid in (5, 7)}
    _report_row_prefill(rows, _queued_row_prefill(rows, None, [batch, batch]))
    _report_row_prefill(rows, _queued_row_prefill(rows, None, [batch]))
    batch._unsloth_prefilled = 6
    queued, batch._unsloth_prefilled = _queued_row_prefill(rows, None, [batch]), 4   # rolled back before its report
    _report_row_prefill(rows, queued)
    assert heard[5] == heard[7] == [(4, 9, 2)] and 3 not in heard
    assert _queued_row_prefill(rows, None, [types.SimpleNamespace(uids=[5], prompt_cache=[])]) == ()
    failing = _PromptProgress(lambda *_: 1 / 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert failing(1, 2, 0) is False and failing.callback is None
    # A row's callback holds its stream weakly, so dropping the stream releases it (and its lock) at once.
    dropped = _open_stream(monkeypatch, max_tokens=2)
    dropped.add(GenerationRequest(prompt_token_ids=[9], prompt_progress=print))
    ref = weakref.ref(dropped)
    gc.disable()
    try:
        del dropped
        assert ref() is None
    finally:
        gc.enable()
        if ref() is not None:
            ref().close()


def test_a_prefill_bar_tells_the_open_callback_each_chunk(monkeypatch):
    from unsloth_zoo.mlx import generate

    class Bar:  # the tqdm surface generate_step uses
        def __init__(self, *args, **kwargs): self.n = 0
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def update(self, n): self.n += n

    module = types.SimpleNamespace(generate_step=object(), tqdm=Bar)
    monkeypatch.setattr(generate, "_resolve_module_attr", lambda names, attribute: module)

    def prefill(desc="Prefill"):
        with module.tqdm(total=10, desc=desc, unit="tok") as bar:
            bar.update(4)
            bar.update(5)
        return bar.n

    heard = []
    with generate.vlm_prefill_progress(lambda *progress: heard.append(progress)):
        assert prefill() == 9 and prefill("Decode") == 9
        installed = module.tqdm
    assert prefill() == 9 and heard == [(4, 10), (9, 10)]
    with generate.vlm_prefill_progress(print):
        assert module.tqdm is installed

    def held(sink=heard):  # a reply generator closed from another context than the one that opened it
        with generate.vlm_prefill_progress(lambda *progress: sink.append(progress)):
            yield
    opened, reply = contextvars.copy_context(), held()
    opened.run(next, reply)
    contextvars.copy_context().run(reply.close)
    assert opened.run(prefill) == 9 and heard == [(4, 10), (9, 10)]
    outer = []
    with generate.vlm_prefill_progress(lambda *progress: outer.append(progress)):
        reply = held()
        next(reply)
        with module.tqdm(total=10, desc="Prefill") as bar:
            bar.update(1)
            contextvars.copy_context().run(reply.close)
            bar.update(1)
        assert prefill() == 9 and outer == [(4, 10), (9, 10)] and heard[2:] == [(1, 10)]
    inner = []
    first, second = held(), held(inner)  # closed out of order in one context
    next(first), next(second), first.close()
    assert prefill() == 9 and inner == [(4, 10), (9, 10)] and len(heard) == 3
    second.close()
    for _ in range(3):
        reply = held()
        opened.run(next, reply)
        contextvars.copy_context().run(reply.close)
    assert opened.run(generate._PREFILL_PROGRESS.get)[1] is None
    replies = [held() for _ in range(4)]  # each opened before the one before it closes
    for previous, reply in zip([None, *replies], replies):
        opened.run(next, reply)
        if previous is not None:
            contextvars.copy_context().run(previous.close)
    assert opened.run(generate._PREFILL_PROGRESS.get)[1][1] is None
    with pytest.raises(TypeError, match="callback must be callable"):
        generate.vlm_prefill_progress(None).__enter__()


def test_vlm_adapter_reports_admission_stall_without_counting_polls():
    # Prefill yields eventless polls, so only impossible admission is a stall.
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter
    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults = GenerationDefaults()
    def state(prompt_batch):
        return types.SimpleNamespace(_prompt_batch=prompt_batch,
                                     _generation_batch=[], _unprocessed_sequences=[1])
    assert (adapter._admission_stalled(state(object())), adapter._admission_stalled(state(None))) == (False, True)


def test_vlm_adapter_drives_the_generator_until_every_row_finishes():
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter
    generator = _vlm_stub(events=[[(0, 1, None)], [(0, 3, "stop")]])(
        object(), object())
    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults = GenerationDefaults()
    adapter.processor = _CharTokenizer()
    results = _results(adapter._drive(generator, [0], [0]))
    assert ([r.token_ids for r in results], results[0].finish_reason) == ([[1]], "stop")


def test_vlm_adapter_isolates_detokenizers_and_reads_scalar_logprobs():
    # A shared-detokenizer processor must not interleave sequences into one buffer.
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter
    class SharedDetokenizerTokenizer(_CharTokenizer):
        def __init__(self):
            self._shared = _CharDetokenizer(self)
        @property
        def detokenizer(self):
            return self._shared
    processor = types.SimpleNamespace(tokenizer=SharedDetokenizerTokenizer())
    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults = GenerationDefaults()
    adapter.processor = processor
    generator = _vlm_stub(events=[
        [(0, 1, None), (1, 4, None)], [(0, 3, "stop"), (1, 3, "stop")]])(
        object(), object())
    results = _results(adapter._drive(generator, [0, 1], [0, 1], prompt_token_count=37))
    # Distinct buffers: a shared one concatenates both sequences into the first.
    assert [(r.token_ids, r.text) for r in results] == [
        ([1], "hello "), ([4], "tailSTOPsuffix")] and results[0].logprobs == [-0.5]
    assert [r.prompt_token_count for r in results] == [37, 37]
    adapter.defaults = GenerationDefaults(token_ids_only=True)
    stub = _vlm_stub(events=[[(0, 1, None)], [(0, 3, "stop")]])(object(), object())
    assert [(r.token_ids, r.text, r.logprobs) for r in _results(adapter._drive(stub, [0], [0]))] == [([1], "", [])]
    # Recorded log-probs and heads run through the stop token, which is scored but not emitted.
    adapter.defaults = GenerationDefaults(token_ids_only=True, logprob_arrays=True, logprob_top_k=2)
    inf = float("inf")
    stub = _vlm_stub(events=[[(0, 1, None), (1, 2, None)], [(0, 3, "length"), (1, 4, "stop")]])(None, None)
    assert [(r.token_ids, r.logprob_array.tolist(), *(part.tolist() for part in r.logprob_head)) for r in _results(adapter._drive(stub, [0, 1], [0, 1]))] == [  # noqa: E501
        ([1, 3], [-0.5, -1.5], [[1, -1], [3, -1]], [[-0.5, -inf], [-1.5, -inf]]), ([2], [-1.0, -2.0], [[2, -1], [4, -1]], [[-1.0, -inf], [-2.0, -inf]])]  # padded to k  # noqa: E501


def test_vlm_rows_given_one_prompt_embed_it_once_and_fan_it_out(monkeypatch):
    import numpy as np
    from unsloth_zoo.mlx import generate as engine
    seen, warp = {}, lambda logprobs: logprobs + 1
    monkeypatch.setattr(engine, "_batched_draws_match", lambda: True)
    adapter = engine._VLMBatchAdapter.__new__(engine._VLMBatchAdapter)
    adapter.defaults = GenerationDefaults(token_ids_only=True, batched_draws=True, share_prompt_prefill=True, logits_warp=warp)
    adapter.constructor_params = {"sampler", "compute_logprobs", "top_logprobs_k"}
    adapter.processor, adapter.sample_utils, adapter.make_sampler = types.SimpleNamespace(tokenizer=_CriteriaTokenizer()), None, lambda **k: None
    adapter._wired_limit, adapter._chunked_prefill_kwargs = contextlib.nullcontext, lambda **kw: {}
    adapter._split_prompt_kwargs = lambda kw, n: [{"row": row} for row in range(n)]
    adapter._drive = lambda generator, uids, indices, sampler, **k: seen.update(sampler=sampler, counts=k) or iter(())
    adapter.model = types.SimpleNamespace(config=None, language_model=None, get_input_embeddings=lambda ids, pixels, **k: (
        seen.update(embed=(ids.tolist(), pixels.tolist())), types.SimpleNamespace(to_dict=dict))[1])
    adapter.generator_type = lambda *a, **k: seen.update(ctor=k) or types.SimpleNamespace(insert=lambda ids, max_tokens, prompt_kwargs: (
        seen.update(insert=(ids, prompt_kwargs)), list(range(len(ids))))[1])
    shared, other = {"pixel_values": np.full((1, 2), 7)}, {"pixel_values": np.full((1, 2), 8)}
    list(adapter._run_chunk([GenerationRequest(prompt_token_ids=(1, 2), vision_inputs=inputs, sampling=SamplingParams(
        temperature=1.0, seed=seed)) for seed, inputs in enumerate((shared, other, shared))], [0, 1, 2]))
    assert seen["embed"] == ([[1, 2], [1, 2]], [[7, 7], [8, 8]]) and seen["insert"][0] == [[1, 2]] * 3
    assert seen["insert"][1] == [{"row": 0}, {"row": 1}, {"row": 0}] and seen["insert"][1][0] is not seen["insert"][1][2]
    assert seen["ctor"]["compute_logprobs"] is False and seen["sampler"]._warp is warp and seen["sampler"]._keys is not None
    seen["sampler"]._keys.draw = lambda uids, logprobs: (uids, logprobs)  # the keyed draw itself is covered on Metal
    uids, drawn = seen["sampler"](np.zeros((3, 4)))
    assert uids == [0, 1, 2] and (drawn == 1).all()
    adapter.defaults = GenerationDefaults(token_ids_only=True, logprob_arrays=True, logprob_top_k=2, draw_filter=warp)
    with pytest.raises(ValueError, match="computes no log-probs"): list(adapter._run_chunk([GenerationRequest(prompt_token_ids=(1, 2), vision_inputs=other)], [0]))  # noqa: E501, E701
    assert seen["ctor"]["compute_logprobs"] and seen["ctor"]["top_logprobs_k"] == 2 and seen["ctor"]["sampler"]._warp is warp


def test_vlm_runs_a_whole_group_through_one_generator():
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter
    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults = GenerationDefaults(prefill_batch_size=2, completion_batch_size=4)
    chunks = []
    adapter._group_key = lambda request: "same"
    adapter._run_chunk = lambda requests, indices: (
        chunks.append(list(indices))
        or [GenerationEvent(index = index, result = object()) for index in indices])
    _results(adapter.stream([GenerationRequest(prompt="p") for _ in range(5)]))
    assert chunks == [[0, 1, 2, 3, 4]]


def test_vlm_run_chunk_builds_the_generator_after_embeddings():
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter
    order, seen = [], {}
    ids, embeds = (types.SimpleNamespace(tolist=lambda: [[1], [2]]),
                   types.SimpleNamespace(to_dict=lambda: {"inputs_embeds": "E", "position_ids": None}))
    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults = GenerationDefaults(kv_bits=4, kv_quant_scheme="turboquant", prefill_step_size=8192, stop_token_ids=(5,))
    adapter.processor = types.SimpleNamespace(tokenizer=_CriteriaTokenizer())
    adapter.constructor_params = {"prefill_batch_size", "completion_batch_size", "sampler", "stop_tokens", "kv_bits", "kv_quant_scheme", "quantized_kv_start", "prefill_step_size"}  # noqa: E501
    adapter.prepare_inputs = lambda *a, **k: {"input_ids": ids, "extra": "D", "position_ids": "P"}  # noqa: E501
    adapter.make_sampler = lambda **k: object()
    adapter._add_special_tokens = lambda: True
    adapter._drive = lambda *a, **k: iter(
        [GenerationEvent(index = row, result = k["prompt_token_count"]) for row in a[2]]
    )
    adapter._split_prompt_kwargs = lambda kw, n: (seen.update(kwargs=kw), [{}] * n)[1]
    # Recording on ENTRY proves embeddings run inside the wired-limit context.
    adapter._wired_limit = lambda: _entry_ctx(order)
    adapter._chunked_prefill_kwargs = lambda **kw: (
        order.append("policy"), seen.update(policy=kw), {})[2]
    adapter.model = types.SimpleNamespace(
        config=types.SimpleNamespace(image_token_index=None), language_model=object(),
        get_input_embeddings=lambda *a, **k: (order.append("embed"), embeds)[1])
    adapter.generator_type = lambda *a, **k: (order.append("construct"),
        seen.update(ctor=k, stops=a[1].tokenizer.stopping_criteria), _vlm_stub(events=[[(0, 1, "stop")]])(*a[:2]))[2]
    assert [event.result for event in
            adapter._run_chunk([GenerationRequest(prompt = "p")] * 2, [0, 1])] == [1, 1]
    assert order == ["wired", "embed", "policy", "construct"]
    assert seen["policy"]["prefill_kwargs"]["inputs_embeds"] == "E"
    assert seen["kwargs"]["extra"] == "D"
    # A None embedding field must not overwrite a valid preprocessing value.
    assert seen["kwargs"]["position_ids"] == "P"
    # The KV-quant controls reach the constructor that builds the cache, turboquant from token one.
    assert [seen["ctor"][n] for n in ("kv_bits", "kv_quant_scheme", "quantized_kv_start")] == [4, "turboquant", 0]
    # Per-row keeps configured sizes; EOS stays with the processor.
    assert (seen["ctor"]["prefill_batch_size"], seen["ctor"]["completion_batch_size"]) == (8, 32)
    assert "stop_tokens" not in seen["ctor"]
    assert [seen["stops"](token) for token in (3, 5)] == [False, True] and adapter.processor.tokenizer.stopping_criteria(3)
    assert seen["ctor"]["prefill_step_size"] == 8192
    # A model that must not chunk its prefill still prefills whole.
    adapter._chunked_prefill_kwargs = lambda **kw: {"prefill_step_size": None}
    list(adapter._run_chunk([GenerationRequest(prompt = "p")] * 2, [0, 1]))
    assert seen["ctor"]["prefill_step_size"] is None
    # A prepared chunk prefills its own ids and vision inputs, never re-encoded.
    import numpy as np
    adapter.prepare_inputs = None
    adapter.model.get_input_embeddings = lambda ids, pixels, mask, **k: (seen.update(embed=(ids.tolist(), pixels.tolist(), mask.tolist(), k)), embeds)[1]
    list(adapter._run_chunk([GenerationRequest(prompt_token_ids=(1, i), vision_inputs={"pixel_values": np.full((1, 2), i), "token": 9}) for i in (7, 8)], [0, 1]))
    assert seen["embed"] == ([[1, 7], [1, 8]], [[7, 7], [8, 8]], [[1, 1]] * 2, {"token": 9})
    list(adapter._run_chunk([GenerationRequest(prompt_token_ids=(1, 7), vision_inputs={"images": np.full((1, 2), 7), "grid": [(7,), (8,)]})], [0]))
    assert seen["embed"] == ([[1, 7]], [[7, 7]], [[1, 1]], {"grid": [(7,), (8,)]})


def test_vlm_probe_reads_the_event_class_and_requires_row_aware_draws(monkeypatch):
    from unsloth_zoo.mlx import generate
    from unsloth_zoo.mlx.generate import _probe_vlm_api, row_logits_processors_unavailable_reason
    response = type("Response", (), {"__dataclass_fields__": dict.fromkeys(
        ("uid", "token", "finish_reason", "token_logprob"))})
    class Generator:
        def __init__(self, model, processor, prefill_batch_size=1, completion_batch_size=1):
            self._prompt_batch = self._generation_batch = None
        def insert(self, prompts, max_tokens): pass
        def next(self): pass
        def remove(self, uid): pass
    module = types.SimpleNamespace(
        BatchGenerator=Generator, PromptProcessingBatch=_RowAwareBatch,
        GenerationBatch=type("GenerationBatch", (_RowAwareBatch,), {"Response": response}))
    assert _probe_vlm_api(module)
    module.PromptProcessingBatch = _RowBlindBatch
    with pytest.raises(RuntimeError, match="not told which row"):
        _probe_vlm_api(module)
    monkeypatch.setattr(generate, "_resolve_vlm_batch_module", lambda: module)
    assert "not told which row" in row_logits_processors_unavailable_reason()
    module.PromptProcessingBatch = _RowAwareBatch
    del Generator.remove
    with pytest.raises(RuntimeError, match="BatchGenerator.remove missing"):
        _probe_vlm_api(module)
    Generator.remove = lambda self, uid: None
    del response.__dataclass_fields__["token_logprob"]
    with pytest.raises(RuntimeError, match="lacks token_logprob"):
        _probe_vlm_api(module)


def test_vlm_images_are_decoded_once_and_flow_to_preprocessing():
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter
    loads, seen = [], {}
    decoded = types.SimpleNamespace(size=(8, 8))
    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults = GenerationDefaults()
    adapter.processor = types.SimpleNamespace(tokenizer=_CharTokenizer())
    adapter.process_image = lambda src, shape, proc: loads.append(src) or decoded
    adapter._run_chunk = lambda requests, indices: (
        seen.update(image=requests[indices[0]].image),
        [GenerationEvent(index=indices[0], result=object())])[1]
    _results(adapter.stream([GenerationRequest(prompt="p", image="/tmp/one-use.png")]))
    assert loads == ["/tmp/one-use.png"] and seen["image"] is decoded
    with pytest.raises(ValueError, match="raw bytes"):
        _results(adapter.stream([GenerationRequest(prompt="p", image=b"\x89PNG")]))


def test_vlm_adapter_initializes_against_newer_module_layout(monkeypatch):
    # Newer layout: the package re-exports BatchGenerator while helpers and the event class live on the defining module;
    # __getattr__ delegation is omitted so only that binding is proven.
    import sys
    import mlx_vlm.utils  # noqa: F401  (cache the real module before shadowing)
    from unsloth_zoo.mlx import generate as engine
    response = type("Response", (), {"__dataclass_fields__": dict.fromkeys(
        ("uid", "token", "finish_reason", "token_logprob"))})
    class Generator:
        def __init__(self, model, processor, prefill_batch_size=1,
                     completion_batch_size=1, compute_logprobs=False):
            self._prompt_batch = self._generation_batch = None
        def insert(self, prompts, max_tokens, prompt_kwargs=None,
                   logits_processors=None): pass
        def next(self): pass
        def remove(self, uid): pass
        def close(self): pass
    Generator.__module__ = "mlx_vlm.generate.ar"
    ar = types.ModuleType("mlx_vlm.generate.ar")
    ar.BatchGenerator = Generator
    ar.GenerationBatch = type("GenerationBatch", (_RowAwareBatch,), {"Response": response})
    ar.PromptProcessingBatch = _RowAwareBatch
    ar._split_prompt_kwargs_per_row = lambda kwargs, size: [{}] * size
    ar._SEQUENCE_ALIGNED_PROMPT_KWARGS = frozenset({"position_ids"})
    policy_calls = []
    ar._chunked_prefill_enabled = lambda model, **kwargs: policy_calls.append(model) or True
    bare = types.ModuleType("mlx_vlm.generate")
    bare.BatchGenerator = Generator
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate", bare)
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate.ar", ar)
    adapter = engine._VLMBatchAdapter(object(), _CharTokenizer(), GenerationDefaults())
    # Binds the DEFINING module although the re-exporting one matched first.
    assert adapter.batch_module is ar and adapter.padded_prompt_kwargs == {"inputs_embeds", "position_ids"}
    assert adapter._split_prompt_kwargs({}, 3) == [{}, {}, {}]
    assert adapter._chunked_prefill_kwargs(input_ids=None, prefill_kwargs={}) == {}
    assert policy_calls
    ar._chunked_prefill_enabled = lambda model, **kwargs: False
    assert adapter._chunked_prefill_kwargs(
        input_ids=None, prefill_kwargs={}) == {"prefill_step_size": None}


def test_module_resolution_separates_an_absent_release_from_a_broken_install(monkeypatch):
    # A missing dependency of a candidate must not be reported as an old release.
    import importlib as importlib_module
    from unsloth_zoo.mlx.generate import _resolve_module_attr
    missing = {"mlx_vlm.generate": "timm", "mlx_vlm.generate.ar": "mlx_vlm.generate.ar"}
    def fake_import(name):
        raise ModuleNotFoundError(f"No module named {missing[name]!r}", name=missing[name])
    monkeypatch.setattr(importlib_module, "import_module", fake_import)
    with pytest.raises(ModuleNotFoundError, match="timm"):
        _resolve_module_attr(("mlx_vlm.generate",), "BatchGenerator")
    assert _resolve_module_attr(("mlx_vlm.generate.ar",), "BatchGenerator") is None


def test_vlm_drive_raises_on_true_stall_and_survives_long_prefill():
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter
    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults = GenerationDefaults()
    adapter.processor = types.SimpleNamespace(tokenizer=_CharTokenizer())
    base = _vlm_stub(events=[[(0, 1, "stop")]])
    class LongPrefill(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._prompt_batch, self._unprocessed_sequences = object(), [1]
            self._empty_polls = 3
        @property
        def has_work(self):
            return self._empty_polls > 0 or self._polls < 1
        def next(self):
            if self._empty_polls:
                self._empty_polls -= 1
                if not self._empty_polls:
                    self._prompt_batch, self._generation_batch = None, [1]
                return ([], [])
            return super().next()
    assert _results(
        adapter._drive(LongPrefill(object(), object()), [0], [0])
    )[0].finish_reason == "stop"
    class Stalled(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._prompt_batch, self._generation_batch = None, []
            self._unprocessed_sequences = [1]
        has_work = True
        def next(self):
            return ([], [])
    with pytest.raises(RuntimeError, match="admitted no prompt"):
        _results(adapter._drive(Stalled(object(), object()), [0], [0]))


def test_vlm_stop_strings_trim_and_cancel_the_stopped_row():
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter
    cancelled = []
    class Generator(_vlm_stub(events=[[(0, 2, None)], [(0, 3, None)]])):
        def remove(self, uid): cancelled.append([uid])
    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults = GenerationDefaults(stop_strings=("STOP",))
    adapter.processor = types.SimpleNamespace(tokenizer=_CharTokenizer())
    result = _results(adapter._drive(Generator(object(), object()), [0], [0]))[0]
    # "<ST" + "OP>" completes the stop string: trimmed back to the boundary.
    assert (result.token_ids, result.finish_reason, result.stop_match) == ([], "stop_string", "STOP")
    assert cancelled == [[0]]


def test_generation_mode_serializes_threads_and_rejects_overlapping_tasks():
    # Process-global MLX state is shared by neither threads nor async tasks.
    import asyncio
    import concurrent.futures
    import threading
    from unsloth_zoo.mlx.generate import generation_mode
    model = types.SimpleNamespace(training=True, eval=lambda: None)
    model.named_modules = lambda: [("", model)]
    held, release = threading.Event(), threading.Event()
    def hold():
        with generation_mode(model):
            held.set()
            release.wait(5)  # held open until the probe has run: no timing race
    with concurrent.futures.ThreadPoolExecutor() as pool:
        task = pool.submit(hold)
        try:
            assert held.wait(5)
            acquired = _GENERATION_MODE_LOCK.acquire(True, 0.05)
            if acquired:
                _GENERATION_MODE_LOCK.release()
            assert acquired is False
        finally:
            release.set()
            task.result()
    async def overlap():
        async def inner():
            with generation_mode(model):
                pass
        with generation_mode(model):
            with pytest.raises(RuntimeError, match="async tasks"):
                await asyncio.create_task(inner())
    asyncio.run(overlap())


def test_detokenizer_buffers_partial_characters_and_emits_once():
    # A replacement character marks an incomplete sequence: it contributes nothing until resolved, then appears exactly once.
    from unsloth_zoo.mlx.generate import _PendingResult, _StopStringScanner
    tokenizer = _TableTokenizer({(1,): "hi ", (1, 2): "hi \ufffd", (1, 2, 3): "hi ok"})
    state = _PendingResult(detokenizer=_new_detokenizer(tokenizer),
                           scanner=_StopStringScanner(()))
    for token in (1, 2, 3):
        state.append(tokenizer, token, -0.1)
    state.finish(tokenizer, "length")
    assert state.result(tokenizer).text == "hi ok"


def test_detokenizer_never_re_emits_after_a_shortening_decode():
    from unsloth_zoo.mlx.generate import _PendingResult, _StopStringScanner
    tokenizer = _TableTokenizer({(1,): "hello", (1, 2): "he", (1, 2, 3): "hello there"})
    state = _PendingResult(detokenizer=_new_detokenizer(tokenizer),
                           scanner=_StopStringScanner(()))
    for token in (1, 2, 3):
        state.append(tokenizer, token, -0.1)
    state.finish(tokenizer, "length")
    assert state.result(tokenizer).text == "hello there"


class _EosTokenizer(_CharTokenizer):
    eos_token_id = 3

def _sample_utils():
    """The release's filtering stages, as a seeded sampler reaches for them."""
    return types.SimpleNamespace(
        apply_top_p=lambda x, p: x, apply_min_p=lambda x, p, n: x,
        apply_top_k=lambda x, k: x,
    )

def _results(events):
    out = {}
    for event in events:
        if event.result is not None:
            out[event.index] = event.result
    return [out[index] for index in sorted(out)]


def _audio_events(*specs):
    """Sequential events; an omitted finish models a release carrying no reason; each distinct logprob exposes a
    successor's value committed against its predecessor's token."""
    made = []
    for position, (token, finish) in enumerate(specs):
        fields = {
            "token": token,
            "logprobs": {token: -0.5 - position},
            "prompt_tokens": 40,
        }
        if finish is not None:
            fields["finish_reason"] = finish
        made.append(types.SimpleNamespace(**fields))
    return made

def _audio_adapter(events, tokenizer=None, stops=()):
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter
    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults = GenerationDefaults(stop_strings=stops)
    adapter.processor = types.SimpleNamespace(tokenizer=tokenizer or _CharTokenizer())
    adapter.model = object()
    adapter.sampler = object()
    adapter.sampler_kwargs = {}
    adapter.make_sampler = lambda **k: (adapter.sampler_kwargs.update(k), adapter.sampler)[1]
    adapter.sample_utils = _sample_utils()
    adapter._wired_limit = contextlib.nullcontext
    adapter.stream_calls = []
    adapter.audio_warn_stacklevel = 3
    def stream(*args, **kwargs):
        from unsloth_zoo.mlx.generate import _open_prefill_scope
        adapter.stream_calls.append((args, kwargs))
        scope = _open_prefill_scope()  # as mlx-vlm's Prefill bar reports, before the first event
        if scope is not None:
            scope[0](3, 5)
        yield from events
    adapter.stream_module = types.SimpleNamespace(stream_generate=stream)
    return adapter


def _audio_row(adapter, request):
    """The one row an audio request produces, and the deltas it streamed."""
    events = list(adapter._stream_sequentially(0, request))
    assert all(event.index == 0 for event in events)
    return events[-1].result, "".join(event.delta for event in events)


class _CriteriaTokenizer(_CharTokenizer):
    # Processors stop on ids their eos attribute never lists, so these disagree.
    eos_token_id = 1
    stopping_criteria = staticmethod(lambda token: token == 3)


@pytest.mark.parametrize("specs,tokenizer,expected", [
    # The terminal event repeats the last token; committing it would duplicate.
    (((1, None), (2, None), (2, None)), None, ([1, 2], "length")),
    # No finish reason on the terminal event, but its token is end-of-sequence.
    (((1, None), (3, None)), _EosTokenizer(), ([1], "stop")),
    # The release stops through criteria the tokenizer's eos id does not list.
    (((1, None), (3, None)), _CriteriaTokenizer(), ([1], "stop")),
    # ... and that same authority reports an ordinary token as a length cut-off.
    (((1, None), (2, None), (2, None)), _CriteriaTokenizer(), ([1, 2], "length")),
    (((1, None), (2, "stop")), None, ([1], "stop")),
    (((1, None), (3, "length")), _CriteriaTokenizer(), ([1], "length")),
    # Nothing generated at all: newer releases emit one event with no token.
    (((None, "length"),), None, ([], "length")),
])
def test_audio_fallback_keeps_the_batched_result_contract(monkeypatch, specs, tokenizer, expected):
    from unsloth_zoo.mlx import generate
    monkeypatch.setattr(generate, "_install_prefill_bar", lambda: None)
    heard = []
    watched = _audio_row(_audio_adapter(_audio_events(*specs), tokenizer), GenerationRequest(
        prompt="p", audio="a.wav", prompt_progress=lambda *counts: heard.append(counts)))
    result, streamed = _audio_row(
        _audio_adapter(_audio_events(*specs), tokenizer),
        GenerationRequest(prompt="p", audio="a.wav"))
    assert watched == (result, streamed) and heard == [(3, 5, 0)]
    assert (result.token_ids, result.finish_reason) == expected
    assert streamed == result.text
    # Logprobs must belong to the tokens they sit beside, not to their successors.
    assert result.logprobs == [-0.5 - n for n in range(len(result.token_ids))]
    assert result.text == "".join(_CharTokenizer.pieces[t] for t in result.token_ids)


def test_audio_terminal_event_flushes_text_held_back_during_streaming():
    # Cleanup withholds a trailing space until finalize; losing it truncates.
    tokenizer = _TableTokenizer({(1,): "a ", (1, 2): "a b "}, clean=True)
    result, streamed = _audio_row(
        _audio_adapter(_audio_events((1, None), (2, None), (2, None)), tokenizer),
        GenerationRequest(prompt="p", audio="a.wav"))
    assert (result.token_ids, result.text) == ([1, 2], "a b ")
    assert streamed == result.text


def _shows(processor, ids):
    import mlx.core as mx

    return processor(mx.array(ids), None)


def _pin(token_id, shown = None):
    """A processor with a visible effect, recording the history it was shown."""
    def _processor(tokens, logits):
        if shown is not None:
            shown.append(tokens.tolist())
        return token_id
    return _processor


def test_audio_fallback_forwards_the_request_to_the_stream():
    # A dropped audio payload or ignored control shows up in the stream call.
    adapter = _audio_adapter(_audio_events((1, None), (2, "length")))
    result, _ = _audio_row(adapter, GenerationRequest(
        prompt="p", audio="a.wav", max_tokens=9,
        sampling=SamplingParams(temperature=0.25, top_k=7)))
    assert result.prompt_token_count == 40
    args, kwargs = adapter.stream_calls[0]
    assert args[2] == "p"  # the rendered prompt, after model and processor
    assert (kwargs["audio"], kwargs["max_tokens"]) == ("a.wav", 9)
    assert kwargs["sampler"] is adapter.sampler
    assert (adapter.sampler_kwargs["temp"], adapter.sampler_kwargs["top_k"]) == (0.25, 7)
    assert kwargs["logits_processors"] == [] and "prefill_step_size" not in kwargs
    adapter.defaults = GenerationDefaults(prefill_step_size=8192)
    _audio_row(adapter, GenerationRequest(prompt="p", audio="a.wav"))
    assert adapter.stream_calls.pop()[1]["prefill_step_size"] == 8192
    # Decoding alone is not a reason to drop what the request asked for.
    shown = []
    _result, _ = _audio_row(adapter, GenerationRequest(
        prompt="p", audio="a.wav", logits_processors=[_pin(7, shown)]))
    audio = adapter.stream_calls[1][1]["logits_processors"]
    assert [_shows(f, [4, 5, 6]) for f in audio] == [7]
    # An audio row starts its history where every other row does.
    assert shown == [[6]]


def test_an_audio_row_decodes_with_the_quantization_the_batch_was_given():
    from unsloth_zoo.mlx.generate import _KV_QUANT_CONTROLS, _validate_vlm_requests
    # Each one validation accepts, as given: a sequential turboquant row keeps mlx-vlm's own start.
    for kw in ({"kv_bits": 4, "kv_group_size": 32, "kv_quant_scheme": "uniform"}, {"kv_bits": 4, "kv_quant_scheme": "turboquant", "quantized_kv_start": 9}, {"kv_bits": 4.5}):  # noqa: E501
        adapter = _audio_adapter(_audio_events((1, None), (2, "length")))
        adapter.defaults = GenerationDefaults(**kw)
        assert _validate_vlm_requests([GenerationRequest(prompt = "p", audio = "a.wav")], adapter.defaults)
        _audio_row(adapter, GenerationRequest(prompt = "p", audio = "a.wav"))
        assert {k: v for k, v in adapter.stream_calls[0][1].items() if k in _KV_QUANT_CONTROLS} == kw


def test_a_turboquant_batch_without_a_start_quantizes_from_the_first_token():
    from unsloth_zoo.mlx.generate import _batch_kv_quant_options
    for kw in ({"kv_bits": 4.5}, {"kv_bits": 4, "kv_quant_scheme": "turboquant"}):
        assert _batch_kv_quant_options(GenerationDefaults(**kw)) == {**kw, "quantized_kv_start": 0}
    assert _batch_kv_quant_options(GenerationDefaults(kv_bits = 4)) == {"kv_bits": 4}  # uniform: start stays mlx-vlm's


def test_audio_fallback_honours_stop_strings():
    # Audio reaches the same scanner: "<ST" + "OP>" completes the stop string.
    result, _streamed = _audio_row(
        _audio_adapter(_audio_events((2, None), (3, None), (3, "length")),
                       stops=("STOP",)),
        GenerationRequest(prompt="p", audio="a.wav"))
    assert (result.token_ids, result.finish_reason, result.stop_match) == (
        [], "stop_string", "STOP")


def test_audio_requests_reach_the_fallback_through_the_public_entry_point(monkeypatch):
    # The tests above drive the adapter directly and would stay green if the old blanket audio rejection came back; this
    # test goes through the public entry point.
    from unsloth_zoo.mlx import generate as engine
    seen = []
    monkeypatch.setattr(engine._VLMBatchAdapter, "_decode_image", lambda self, r: r)
    monkeypatch.setattr(
        engine._VLMBatchAdapter, "_stream_sequentially",
        lambda self, index, request: iter(
            [GenerationEvent(index=index,
                             result=seen.append(request.audio) or "audio")]))
    model = types.SimpleNamespace(_is_vlm_model=True, training=False, eval=lambda: None)
    model.named_modules = lambda: [("", model)]
    request = [GenerationRequest(prompt="p", audio="a.wav")]
    with pytest.warns(RuntimeWarning, match="decode one at a time") as collected:
        results = engine.generate_batch(model, object(), request)
    assert (results, seen) == (["audio"], ["a.wav"])
    assert collected[0].filename == __file__
    with pytest.warns(RuntimeWarning, match="decode one at a time") as collected:
        _results(engine.stream_batch(model, object(), request))
    assert collected[0].filename == __file__
    # The at-most-one-media invariant has to survive audio becoming supported.
    with pytest.raises(ValueError, match="audio with other media"):
        engine.generate_batch(model, object(),
                              [GenerationRequest(prompt="p", image=object(), audio="a.wav")])
    for batch, options, match in ((False, {}, "not a BatchStream"), (True, {"logits_warp": abs}, "takes no logits_warp")):
        with pytest.raises(ValueError, match=match): engine._validate_vlm_defaults(GenerationDefaults(logprob_arrays=True, **options), batch=batch)  # noqa: E501, E701
    with pytest.raises(ValueError, match="or logprob_arrays"): engine.generate_batch(model, object(), request, defaults=GenerationDefaults(logprob_arrays=True))  # noqa: E501, E701


def test_audio_requests_decode_alone_while_the_rest_of_the_batch_still_batches():
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter
    adapter = _audio_adapter(_audio_events((1, None), (2, "length")))
    batched = []
    adapter._decode_image = lambda request: request
    adapter._group_key = lambda request: "g"
    adapter._run_chunk = lambda chunk, indices: (
        batched.append(list(indices)),
        [GenerationEvent(index = index, result = "batched") for index in indices])[1]
    requests = [GenerationRequest(prompt="a"), GenerationRequest(prompt="b", audio="a.wav"),
                GenerationRequest(prompt="c")]
    with pytest.warns(RuntimeWarning, match="decode one at a time"):
        results = _results(_VLMBatchAdapter.stream(adapter, requests))
    assert batched == [[0, 2]]
    assert [results[0], results[2]] == ["batched", "batched"]
    assert results[1].token_ids == [1]


@pytest.mark.parametrize("audio", [None, [0.0, 0.1]])
def test_vision_generation_resolves_the_saved_processor(monkeypatch, audio):
    # A text-only multimodal load publishes its inner tokenizer, so the typed core resolves the saved processor for both it and fast_generate.
    from unsloth_zoo.mlx.generate import generate_batch as engine_generate_batch
    from unsloth_zoo.mlx import generate as engine
    seen = {}
    class _Adapter:
        def __init__(self, model, tok, defaults, **kwargs): seen["tok"] = tok
        def stream(self, requests):
            return iter([GenerationEvent(index=0, result="ok")])
    monkeypatch.setattr(engine, "_VLMBatchAdapter", _Adapter)
    monkeypatch.setattr(engine, "generation_mode", lambda model, call: seen.update(call=call) or contextlib.nullcontext())
    processor = object()
    model = types.SimpleNamespace(_is_vlm_model=True, _processor=processor)
    assert engine_generate_batch(model, object(), [GenerationRequest(prompt="a", audio=audio)]) == ["ok"]
    assert seen["tok"] is processor and seen["call"] == ("batch", "vision", *(() if audio is None else ("audio",)))


def _knob_sampler(**knobs):
    import mlx.core as mx
    token = (int(round(knobs["temp"] * 10)) + 10 * int(round(knobs["top_p"] * 10))
             + 100 * knobs["top_k"] + 1000 * int(round(knobs["min_p"] * 10)))
    return lambda logprobs: mx.array([token])


def _batched_generator(prompt_uids = None, generation_uids = None):
    def batch(uids):
        return None if uids is None else types.SimpleNamespace(uids = list(uids))

    return types.SimpleNamespace(_prompt_batch = batch(prompt_uids),
                                 _generation_batch = batch(generation_uids))


def _warm(temps):
    return [SamplingParams(temperature = temp) for temp in temps]


def test_a_per_row_sampler_places_each_row_by_the_batch_and_builds_its_own_knobs():
    """The batch's own row order decides placement, and every knob reaches its row."""
    import mlx.core as mx
    sampler = _PerRowSampler(
        _warm([0.1, 0.2, 0.3]),
        sample_utils_module = types.SimpleNamespace(),
        make_sampler = _knob_sampler,
    )
    sampler.bind_uids([10, 20, 30])
    sampler.row_uids = [30, 20, 10]
    logprobs = mx.zeros((3, 4))

    sampler.bind_generator(_batched_generator(generation_uids = [10, 20, 30]))
    assert sampler.sample_target(logprobs, row_ids = [0] * 3,
                                 positions = [1, 2, 3]).tolist() == [1, 2, 3]
    sampler.bind_generator(_batched_generator(generation_uids = [30, 10, 20]))
    assert sampler.sample_target(logprobs, row_ids = [0] * 3,
                                 positions = [4, 5, 6]).tolist() == [3, 1, 2]
    sampler.bind_generator(_batched_generator(generation_uids = [30, 20]))
    assert sampler.sample_target(mx.zeros((2, 4)), row_ids = [0] * 2,
                                 positions = [7, 8]).tolist() == [3, 2]

    knobs = _PerRowSampler(
        [SamplingParams(temperature = 0.5), SamplingParams(temperature = 0.5, top_p = 0.8),
         SamplingParams(temperature = 0.5, top_k = 3),
         SamplingParams(temperature = 0.5, min_p = 0.2)],
        sample_utils_module = types.SimpleNamespace(), make_sampler = _knob_sampler,
    )
    knobs.bind_uids([10, 20, 30, 40])
    knobs.bind_generator(_batched_generator(generation_uids = [10, 20, 30, 40]))
    assert knobs.sample_target(mx.zeros((4, 4)), row_ids = [0] * 4,
                               positions = [1, 2, 3, 4]).tolist() == [5, 85, 305, 2005]


_UNREADABLE: dict = {}
exec(compile(
    "def draw(self):\n"
    "    return _sample_with_positions(self.sampler, None, row_ids=[0], positions=[1])\n",
    "<generated>", "exec"), _UNREADABLE)


def test_a_row_is_reported_as_it_goes_and_says_what_it_consumed_and_produced():
    """Deltas as they settle then the result once, with running counts on every event."""
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter

    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults = GenerationDefaults()
    adapter.processor = types.SimpleNamespace(tokenizer=_CharTokenizer())
    generator = _vlm_stub(events=[
        [(0, 1, None), (1, 1, None)],
        [(0, 2, "length"), (1, 1, None)],
        [(1, 2, "length")],
    ])(object(), object())
    events = list(adapter._drive(generator, [0, 1], [7, 9], prompt_token_count = 5))
    finished = [index for index, event in enumerate(events) if event.result is not None]
    nine = [index for index, event in enumerate(events) if event.index == 9]

    assert {event.index for event in events} == {7, 9}
    assert events[finished[0]].index == 7
    assert any(index < finished[0] for index in nine)
    assert any(index > finished[0] for index in nine)
    assert [event.prompt_tokens for event in events] == [5] * len(events)
    # The exact running count: a fixed one would answer every stop the same way.
    assert [event.generated_tokens for event in events if event.index == 7] == [1, 2]
    assert [event.generated_tokens for event in events if event.index == 9] == [1, 2, 3]
    for index in (7, 9):
        row = [event for event in events if event.index == index]
        assert "".join(event.delta for event in row) == row[-1].result.text
        assert row[-1].generated_tokens == len(row[-1].result.token_ids)


class _OpenBatchGenerator:
    """A BatchGenerator reporting one token per row per step, while it has tokens left."""

    def __init__(self, *_args, **_kwargs):
        self.rows: dict[int, int] = {}
        self.removed: list[int] = []
        self.closed, self.steps, self._next_uid = False, 0, 100

    def insert(self, prompts, max_tokens=None, samplers=None, logits_processors=None):
        uids = []
        for index in range(len(prompts)):
            self._next_uid += 1
            self.rows[self._next_uid] = int((max_tokens or [1])[index])
            uids.append(self._next_uid)
        return uids

    def next_generated(self):
        self.steps += 1
        events = []
        for uid in list(self.rows):
            self.rows[uid] -= 1
            events.append(types.SimpleNamespace(
                uid=uid, token=1, logprobs=[-9.0, -0.1, -0.2, -0.3],
                finish_reason="length" if self.rows[uid] <= 0 else None,
            ))
            if self.rows[uid] <= 0:
                del self.rows[uid]
        return events

    def remove(self, uids):
        self.removed.extend(uids)
        for uid in uids:
            self.rows.pop(uid, None)

    def close(self):
        self.closed = True


def _open_stream(monkeypatch, generator_type=_OpenBatchGenerator, **defaults):
    """A BatchStream over a fake generator, with the generation lock stubbed out."""
    from unsloth_zoo.mlx import generate as module
    from unsloth_zoo.mlx.generate import BatchStream

    def adapter(model, tok, defaults_):
        built = object.__new__(_TextBatchAdapter)
        built.model, built.tokenizer, built.defaults = model, tok, defaults_
        built.batch_generator_type, built.sample_utils = generator_type, None
        built.make_sampler = lambda **_kwargs: None
        return built

    monkeypatch.setattr(module, "_TextBatchAdapter", adapter)
    monkeypatch.setattr(module, "_generation_cache_hygiene", contextlib.nullcontext)
    monkeypatch.setattr(module, "_snapshot_metal_limits", dict)
    monkeypatch.setattr(module, "_restore_metal_limits", lambda _snapshot: None)
    model = types.SimpleNamespace(training=False, eval=lambda: None)
    model.named_modules = lambda: [("", model)]
    tokenizer = _CharTokenizer()
    tokenizer.eos_token_ids = ()
    return BatchStream(model, tokenizer, defaults=GenerationDefaults(**defaults))


def test_a_batch_left_open_patches_the_cache_before_it_decodes(monkeypatch):
    """mlx-lm's ArraysCache.advance strands a Metal buffer per token until patched."""
    from unsloth_zoo.mlx import generate as engine

    installed = []
    monkeypatch.setattr(
        engine, "_install_arrays_cache_advance_fix", lambda: installed.append(True))
    stream = _open_stream(monkeypatch, max_tokens=2)
    try:
        assert installed == [True]
    finally:
        stream.close()


def test_rows_join_and_leave_a_batch_while_the_rest_of_it_runs_on(monkeypatch):
    """A later request joins the batch already running, and a cancelled row leaves it."""
    stream = _open_stream(monkeypatch, max_tokens=8)
    try:
        stream.add(GenerationRequest(prompt_token_ids=[9], max_tokens=8))
        assert [event.index for _ in range(2) for event in stream.step()] == [0, 0]
        assert stream.add(GenerationRequest(prompt_token_ids=[9, 9, 9], max_tokens=8)) == 1
        assert [event.index for _ in range(2) for event in stream.step()] == [0, 1, 0, 1]

        managed = stream.withdraw(1)
        assert managed is not None and managed.finish_reason == "stop"
        assert managed.prompt_token_count == 3
        assert managed.text and len(managed.token_ids) == len(managed.logprobs) > 0
        assert stream._session.generator.removed == [102]
        assert [event.index for event in stream.step()] == [0]
        assert stream.rows_in_flight == 1
        assert stream.withdraw(1) is None and stream.withdraw(7) is None
        assert stream.cancel(1) is False, "and the older answer is the same answer"
    finally:
        stream.close()


class _OpenVLMGenerator:
    """mlx-vlm's open-batch surface: insert answers with uids, next reports."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.inserted, self.removed, self.events = [], [], []
        self.closed = False
        self._next_uid = 0
        self._prompt_batch = None
        self._generation_batch = types.SimpleNamespace(uids = [])
        self._unprocessed_sequences = []
        self._cache_eval_interval, self.stream = 0, None

    def insert(self, prompts, max_tokens, **kwargs):
        self.inserted.append((list(prompts), list(max_tokens), kwargs))
        uids = list(range(self._next_uid, self._next_uid + len(prompts)))
        self._next_uid += len(prompts)
        self._generation_batch.uids.extend(uids)
        return uids

    @property
    def has_work(self):
        return bool(self.events)

    def next(self):
        return [], self.events.pop(0) if self.events else []

    def remove(self, uid):
        self.removed.append(uid)

    def close(self):
        self.closed = True


def _vlm_adapter(generator_type = None):
    """The release surface a vision session actually uses, over fakes."""
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter

    def keeps_nothing(input_ids, *a, **k):
        width = len(input_ids.tolist()[0])
        embeds = types.SimpleNamespace(shape = (1, width, 4), width = width)
        return types.SimpleNamespace(to_dict = lambda: {"inputs_embeds": embeds})

    adapter = types.SimpleNamespace(
        defaults = GenerationDefaults(max_tokens = 5),
        processor = types.SimpleNamespace(tokenizer = _CharTokenizer()),
        sample_utils = types.SimpleNamespace(),
        make_sampler = lambda **knobs: (lambda logprobs: logprobs),
        constructor_params = {"prefill_batch_size", "completion_batch_size",
                              "sampler", "compute_logprobs", "prefill_step_size"},
        padded_prompt_kwargs = frozenset({"inputs_embeds", "position_ids"}),
        model = types.SimpleNamespace(
            config = types.SimpleNamespace(image_token_index = None),
            language_model = object(),
            get_input_embeddings = keeps_nothing,
        ),
        prepare_inputs = lambda processor, **k: {
            "input_ids": types.SimpleNamespace(
                tolist = lambda: [[1] * len(k["prompts"][0])]),
        },
        generator_type = generator_type or _OpenVLMGenerator,
    )
    adapter.wired = []
    adapter._row_logits_processors = types.MethodType(
        _VLMBatchAdapter._row_logits_processors, adapter)
    adapter._wired_limit = lambda: _wired_ctx(adapter.wired)
    adapter._decode_image = lambda request: request
    adapter._prompt_inputs = types.MethodType(_VLMBatchAdapter._prompt_inputs, adapter)
    adapter._add_special_tokens = lambda: True
    adapter._split_prompt_kwargs = lambda kwargs, n: [dict(kwargs)] * n
    adapter._admission_stalled = lambda generator: False
    adapter._stall_error = lambda: RuntimeError("stalled")
    return adapter


def _vlm_session(generator_type = None, **defaults):
    from unsloth_zoo.mlx.generate import _VLMBatchSession

    adapter = _vlm_adapter(generator_type)
    adapter.defaults = GenerationDefaults(max_tokens = 5, **defaults)
    adapter.constructor_params = adapter.constructor_params | set(defaults)
    return _VLMBatchSession(adapter)


def test_an_open_batch_builds_its_cache_with_the_quantization_it_was_given():
    with contextlib.closing(_vlm_session(kv_bits = 8, kv_group_size = 32)) as session:
        assert [session.generator.kwargs[n] for n in ("kv_bits", "kv_group_size")] == [8, 32]
    with contextlib.closing(_vlm_session(kv_bits = 4, kv_quant_scheme = "turboquant", quantized_kv_start = None)) as session:  # noqa: E501
        assert session.generator.kwargs["quantized_kv_start"] == 0  # from the first token, not mlx-vlm's 5000
    with contextlib.closing(_vlm_session(prefill_step_size = 8192)) as session:
        assert session.generator.kwargs["prefill_step_size"] == 8192
    with contextlib.closing(_vlm_session(stop_token_ids = ())) as session:  # stops on nothing, not the EOS
        assert session.generator.args[1].tokenizer.stopping_criteria.eos_token_ids == []


@pytest.mark.parametrize("limit", [2048, 4096, 8192])
def test_auto_offload_caps_large_prefill_once_without_changing_defaults(limit):
    from unsloth_zoo.mlx.generate import _prefill_step_option; model = types.SimpleNamespace(_unsloth_auto_prefill_step=limit); defaults = GenerationDefaults(prefill_step_size=8193)
    with pytest.warns(UserWarning, match=f"8193 to {limit}"): assert _prefill_step_option(defaults, model=model) == {"prefill_step_size": limit}
    with warnings.catch_warnings(record=True) as seen:
        assert _prefill_step_option(defaults, model=model) == {"prefill_step_size": limit} and _prefill_step_option(GenerationDefaults(), model=model) == {} and all(_prefill_step_option(GenerationDefaults(prefill_step_size=n), model=types.SimpleNamespace(_unsloth_auto_prefill_step=limit)) == {"prefill_step_size": n} for n in (limit-1, limit)) and not seen and defaults.prefill_step_size == 8193 and _prefill_step_option(defaults, model=object()) == {"prefill_step_size": 8193}


@pytest.mark.parametrize("consumer", ["test_adapter_removes_stop_matches_and_closes_on_failure", "test_audio_fallback_forwards_the_request_to_the_stream", "test_vlm_run_chunk_builds_the_generator_after_embeddings", "test_an_open_batch_builds_its_cache_with_the_quantization_it_was_given", None])
def test_prefill_consumers_forward_the_loaded_model(monkeypatch, consumer):
    from unsloth_zoo.mlx import generate
    class Reached(Exception): pass
    def check(*a, model=None, **k): assert model is not None; raise Reached
    monkeypatch.setattr(generate, "_prefill_step_option", check)
    if consumer is None:
        adapter = _vlm_adapter(); adapter._prompt_inputs = lambda rows: {"input_ids": __import__("numpy").array([[1, 2]])}
        session = object.__new__(generate._SpeculativeBatchSession); session.__dict__.update(adapter=adapter, speculative=types.SimpleNamespace(admit=lambda *a, **k: None), tokenizer=adapter.processor.tokenizer, stop_tokens=frozenset(), _next_row=0, _resume=lambda *a: 0, _embedded=lambda n: contextlib.nullcontext())
    with pytest.raises(Reached): globals()[consumer]() if consumer else session.add(GenerationRequest(prompt="p"))


@pytest.mark.parametrize("requests", [1, 2, "cancelled"])
def test_speculative_batch_primes_a_lone_row_before_its_first_token(monkeypatch, requests):
    from unsloth_zoo.mlx import generate, speculative
    joined, retired, engine = [], [], types.SimpleNamespace(rows=[], retiring={}, round_refusal=None, lm=None, controller=None, drafter=None, _materialize_deferred=lambda: None, step=lambda waiting: iter(()), add=lambda row, initial_tree_rows=0: (engine.rows.append(row.uid), joined.append(initial_tree_rows)))
    adapter = _vlm_adapter(); adapter._prompt_inputs = lambda rows: {"input_ids": __import__("numpy").array([[1, 2]])}; monkeypatch.setattr(speculative, "_initial_tree_rows", lambda *_: 8)
    session = object.__new__(generate._SpeculativeBatchSession); session.__dict__.update(adapter=adapter, engine=engine, speculative=types.SimpleNamespace(admit=lambda m, row, *a, **k: (__import__("dataclasses").replace(row, pending=3, cache=[row.uid]), 0.0)), tokenizer=adapter.processor.tokenizer, stop_tokens=frozenset(), _next_row=0, _held=None, _layout=None, _pending={}, _drawn={}, usable=True, _resume=lambda *a: 0, _embedded=lambda n: contextlib.nullcontext([n]))
    if requests == "cancelled": assert session.cancel(session.add(GenerationRequest(prompt="p", prompt_cache_state=types.SimpleNamespace(open=print, checkpoint=print, retire=lambda entries: retired.append(entries()))))) and retired == [[0]] and not engine.rows
    [session.add(GenerationRequest(prompt="p")) for _ in range(2 if requests == 2 else 1)]
    events, before = session.step(), list(joined)
    assert next(events) and session.usable and (before, joined) == (([0, 0], [0, 0]) if requests == 2 else ([], [8]))


@pytest.mark.parametrize("vlm", [False, True])
def test_public_generate_caps_prefill_to_the_auto_offload_plan(monkeypatch, vlm):
    import unsloth_zoo.mlx.loader as loader
    seen = []

    def stream_generate(*args, prefill_step_size = None, **kwargs):
        seen.append(prefill_step_size)
        yield types.SimpleNamespace(token = 2, finish_reason = "stop")

    monkeypatch.setattr(importlib.import_module("mlx_vlm" if vlm else "mlx_lm"), "stream_generate", stream_generate)
    tokenizer = types.SimpleNamespace(bos_token = None, eos_token_ids = {2})
    model = types.SimpleNamespace(_tokenizer = tokenizer, _is_vlm_model = vlm, _unsloth_auto_prefill_step = 2048,
                                  _processor = types.SimpleNamespace(tokenizer = tokenizer), config = None)
    call = loader._mlx_generate_vlm if vlm else loader._mlx_generate
    with pytest.warns(UserWarning, match = "8192 to 2048"):
        call(model, input_ids = [[1, 3]], max_new_tokens = 1, prefill_step_size = 8192)
    call(model, input_ids = [[1, 3]], max_new_tokens = 1, prefill_step_size = 512)
    assert seen == [2048, 512]


def test_public_generate_repetition_penalty_sees_the_whole_history(monkeypatch):
    import unsloth_zoo.mlx.loader as loader
    mx = pytest.importorskip("mlx.core")
    seen = []

    def stream_generate(*args, logits_processors = None, **kwargs):
        seen.append(logits_processors)
        yield types.SimpleNamespace(token = 2, finish_reason = "stop")

    monkeypatch.setattr(importlib.import_module("mlx_lm"), "stream_generate", stream_generate)
    tokenizer = types.SimpleNamespace(bos_token = None, eos_token_ids = {2})
    model = types.SimpleNamespace(_tokenizer = tokenizer, _is_vlm_model = False, config = None)
    prompt, generated = list(range(30)), list(range(40, 65))
    loader._mlx_generate(model, input_ids = [prompt], max_new_tokens = 40, repetition_penalty = 2.0)
    (processor,) = seen[0]
    # mlx-lm 0.31 shows a processor the last prompt token onward, 0.32 the whole prompt.
    for history in (prompt[-1:] + generated, prompt + generated):
        out = processor(mx.array(history), mx.ones((1, 80)))
        assert {i for i in range(80) if float(out[0, i]) != 1.0} == set(prompt + generated)
        assert float(out[0, 0]) == 0.5 and float(out[0, 79]) == 1.0


def test_public_generate_keeps_mlx_lm_processor_order(monkeypatch):
    import unsloth_zoo.mlx.loader as loader
    pytest.importorskip("mlx.core")
    seen = []

    def stream_generate(*args, logits_processors = None, **kwargs):
        seen.append(logits_processors)
        yield types.SimpleNamespace(token = 2, finish_reason = "stop")

    def make_logits_processors(**kwargs):
        return [name for name, value in kwargs.items() if value is not None]

    monkeypatch.setattr(importlib.import_module("mlx_lm"), "stream_generate", stream_generate)
    monkeypatch.setattr(importlib.import_module("mlx_lm.sample_utils"), "make_logits_processors", make_logits_processors)
    tokenizer = types.SimpleNamespace(bos_token = None, eos_token_ids = {2})
    model = types.SimpleNamespace(_tokenizer = tokenizer, _is_vlm_model = False, config = None)
    loader._mlx_generate(model, input_ids = [[3, 4]], max_new_tokens = 4, logit_bias = {3: 2.0},
                         repetition_penalty = 2.0, presence_penalty = 3.0, frequency_penalty = 1.0)
    bias, penalty, *rest = seen[0]
    assert bias == "logit_bias" and callable(penalty) and rest == ["presence_penalty", "frequency_penalty"]


def test_a_failed_range_read_returns_only_after_every_worker_left_its_views(monkeypatch):
    offload = pytest.importorskip("unsloth_zoo.mlx.offload")
    done, release = [], threading.Event()

    def read_all(fd, view, offset):
        if offset == 0:
            raise OSError("EIO")
        release.wait(5)
        done.append(offset)

    monkeypatch.setattr(offload, "_read_all", read_all)
    jobs = [(0, offset, None) for offset in range(offload._SERIAL_READS + 8)]
    threading.Timer(0.2, release.set).start()
    with pytest.raises(OSError, match = "EIO"):
        offload.read_ranges(jobs)
    assert sorted(done) == list(range(1, len(jobs)))


def test_the_causal_launch_probe_fills_staged_rows_before_it_evaluates(monkeypatch):
    inference = pytest.importorskip("unsloth_zoo.mlx.inference")
    mx = pytest.importorskip("mlx.core")
    order = []
    monkeypatch.setattr(inference, "_staged_ready", lambda: order.append("fill"))
    monkeypatch.setattr(inference, "_exact_attention_rows", lambda *a: (order.append("build"), mx.zeros((1,)))[1])
    assert inference._launched_rows(None, None, None, 1.0, None) is not None and order == ["fill", "build"]


def test_the_fused_gated_delta_step_refuses_a_cache_overriding_its_updates(monkeypatch):
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():
        pytest.skip("needs real mlx-vlm: the shim's ArraysCache is a placeholder, not a cache")
    inference = pytest.importorskip("unsloth_zoo.mlx.inference")
    mx = pytest.importorskip("mlx.core")
    ArraysCache = pytest.importorskip("mlx_vlm.models.cache").ArraysCache
    if not hasattr(ArraysCache, "update_window"):
        pytest.skip("mlx-vlm below 0.7.1 has no ArraysCache.update_window, so no fused decode step")
    monkeypatch.setattr(inference, "_gdn_block_fits", lambda *a: True)
    layer, inputs = types.SimpleNamespace(conv_kernel_size = 4, conv_dim = 8), mx.zeros((1, 1, 8))
    cache = ArraysCache(2)
    cache[0], cache[1] = mx.zeros((1, 3, 8)), mx.zeros((1, 2))
    assert inference._decode_gdn_fits(layer, inputs, None, cache)
    for name in ("update_window", "update_recurrent"):
        setattr(cache, name, getattr(cache, name))
        assert not inference._decode_gdn_fits(layer, inputs, None, cache)
        delattr(cache, name)


def test_the_fused_decode_step_declines_a_qwen3_5_layer_missing_a_pinned_method(monkeypatch):
    inference = pytest.importorskip("unsloth_zoo.mlx.inference")

    class Layer:  # mlx-vlm 0.6.4 to 0.6.16: no _normalize_qk, no _project_gates
        def __call__(self, *a): pass
        def _causal_conv1d_decode(self, *a): pass

    monkeypatch.delenv("UNSLOTH_MLX_FUSED_GDN_DECODE", raising = False)
    for name in ("language", "gated_delta"):
        monkeypatch.setitem(sys.modules, f"mlx_vlm.models.qwen3_5.{name}", types.SimpleNamespace(Qwen3_5GatedDeltaNet = Layer))
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.cache", types.SimpleNamespace())
    assert inference._decode_step_contract(Layer) is None


def test_plain_decode_fusions_follow_the_tensor_units_not_a_chip(monkeypatch):
    inference = pytest.importorskip("unsloth_zoo.mlx.inference")
    for generation, nax_gpu, expected in ((13, False, True), (15, False, True), (17, True, False), (None, False, False)):
        monkeypatch.setattr(inference.nax, "_gpu_generation", lambda: generation)
        monkeypatch.setattr(inference.nax, "_nax_gpu", lambda: nax_gpu)
        assert inference._simd_matrix_gpu() is expected


def test_a_qwen4_moe_block_without_norm_topk_prob_reaches_the_plan(monkeypatch):
    from mlx_simulation import mlx_is_simulated

    # Under the shim the import below would succeed with a placeholder module that stays in sys.modules, and every
    # later test here would then find a fake Qwen4-Exp language module (see the fixture at the top of this file).
    if mlx_is_simulated():
        pytest.skip("needs real mlx-vlm's qwen4_exp.language")
    inference = pytest.importorskip("unsloth_zoo.mlx.inference")
    pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
    reached = []
    monkeypatch.setattr(inference, "_plain_moe_kernels", lambda: object())
    monkeypatch.setattr(inference, "_moe_router_class", lambda native: reached.append(native))
    Block = type("Qwen4ExpSparseMoeBlock", (), {"__module__": "mlx_vlm.models.qwen4_exp.language"})
    block = Block()  # mlx-vlm < 0.7.8 sets no norm_topk_prob and always normalizes
    block.top_k, block.num_experts, block.shared_expert = 10, 512, object()
    assert inference._plain_moe_plan(block, None) is None and reached == [Block]
    block.norm_topk_prob = False
    assert inference._plain_moe_plan(block, None) is None and reached == [Block]


@pytest.mark.parametrize("change", [None, "body", "item", "item_none", "item_set", "bases"])
def test_moe_dispatch_walk_replays_only_what_a_full_walk_binds(change):
    inference = pytest.importorskip("unsloth_zoo.mlx.inference")
    Base = type("Module", (dict,), {"size": 1, "__getattr__": lambda self, k: self[k] if self.get(k) is not None else object.__getattribute__(self, k)})
    Layer = type("Layer", (type("Mid", (type("Inner", (Base,), {}),), {}),), {"__call__": lambda self: self.extra + self.size})
    layers, walks = [Layer(extra = None if change == "item_set" else 1.5), Layer(extra = None if change == "item_none" else 2.5)], {}
    walk = lambda layer, **kw: [(id(s), n, id(v)) for s, n, v in inference._moe_dispatch_bindings((layer,), **kw)]
    walk(layers[0], walks = walks)
    vars(layers[1]).update({"__call__": lambda self: self.keys()} if change == "body" else {})
    layers[1].update({"size": 2} if change == "item" else {})
    Layer.__bases__ = (Base,) if change == "bases" else Layer.__bases__
    traces, shared = dict(walks), walk(layers[1], walks = walks)
    assert shared == walk(layers[1]) and len(walks) == 1 + (change == "bases")
    assert (walks.keys() == traces.keys() and all(walks[k] is v for k, v in traces.items())) is (change is None)


def test_an_unplanned_verify_block_leaves_the_routed_path_to_its_caller():
    inference = pytest.importorskip("unsloth_zoo.mlx.inference")
    mx = pytest.importorskip("mlx.core")
    experts, called = object.__new__(inference._RoutedExperts), []
    experts.verify_plans, experts.batch_plans, experts.plan_classes, experts.plan_sets = {3: None}, {}, (type(None),) * 5, {}
    block = types.SimpleNamespace(training = False)
    assert experts.verify(block, mx.zeros((1, 3, 8)), lambda: called.append(1)) is None and called == []


def test_verifier_code_names_hold_without_co_qualname():
    inference = pytest.importorskip("unsloth_zoo.mlx.inference")
    assert inference._code_name(types.SimpleNamespace(co_name = "f")) == "f"
    assert inference._code_name(test_verifier_code_names_hold_without_co_qualname.__code__).endswith("co_qualname")


def test_a_model_keeping_state_is_seen_to_keep_it_however_it_says_so():
    """A model may do the assignment in a helper, or spell it as something other than a name."""
    from unsloth_zoo.mlx.generate import _keeps_what_it_prepared

    class Submodule:
        def __call__(self, pixels): return pixels

    class Clean:
        def _measure(self, ids): return len(ids)
        def get_input_embeddings(self, ids): return self._measure(ids)

    class Deep:
        def _remember(self, ids): self.language_model._position_ids = ids
        def _prepare(self, ids): self._remember(ids)
        def get_input_embeddings(self, ids): self._prepare(ids)

    class Circular:
        def _left(self, ids): return self._right(ids)
        def _right(self, ids): return self._left(ids)
        def get_input_embeddings(self, ids): return self._left(ids)

    class Tower:
        def __init__(self): self.vision_tower = Submodule()
        def get_input_embeddings(self, ids, pixels): return self.vision_tower(pixels)

    class Opaque:
        get_input_embeddings = Submodule()

    class Subscript:
        def get_input_embeddings(self, ids): self.state["ids"] = ids

    class Unpacked:
        def get_input_embeddings(self, ids): self._ids, self._mask = ids, None

    keeping = [Deep, Opaque, Subscript, Unpacked]
    for model in (Clean, Deep, Circular, Tower, Opaque, Subscript, Unpacked):
        assert _keeps_what_it_prepared(model()) is (model in keeping), model.__name__


def test_a_method_is_read_once_and_never_outlives_its_model(monkeypatch):
    import gc, weakref
    from unsloth_zoo.mlx import generate

    class Model:
        def _measure(self, ids): return len(ids)
        def get_input_embeddings(self, ids): return self._measure(ids)

    reads = []
    source = inspect.getsource
    monkeypatch.setattr(inspect, "getsource", lambda target: reads.append(target) or source(target))
    assert not generate._keeps_what_it_prepared(Model())
    assert not generate._keeps_what_it_prepared(Model())
    assert not generate._draws_by_position(Model, "_measure") and not generate._draws_by_position(Model(), "_measure")
    assert reads == [Model.get_input_embeddings, Model._measure, Model._measure]
    assert generate._binds_self(Model._measure) is generate._binds_self(Model._measure)

    # A method a model defines around itself is remembered only while that model lives.
    model = Model()
    def measure(ids, model = model): return len(ids) + len(vars(model))
    model._measure = measure
    assert not generate._keeps_what_it_prepared(model)
    alive = weakref.ref(model)
    del model, measure, reads[:]
    gc.collect()
    assert alive() is None

    def keeping(self, ids): self._ids = ids

    class Wrapper:
        def __init__(self, wrapped): self.__wrapped__ = wrapped
        def __call__(self, ids): return self.__wrapped__(self, ids)

    wrapper = Wrapper(Model.get_input_embeddings)
    wrapped = types.SimpleNamespace(get_input_embeddings = wrapper, _measure = len)
    assert not generate._keeps_what_it_prepared(wrapped)
    wrapper.__wrapped__ = keeping
    assert generate._keeps_what_it_prepared(wrapped)

    Model._measure.__code__ = keeping.__code__
    assert generate._keeps_what_it_prepared(Model())


_DRAW = "def _sample_with_positions(sampler, logprobs, *, row_ids=None, positions=None): pass\n"
_HELPER = "def _sample_batch_tokens(logits, sampler, *, positions):\n    return _sample_with_positions(sampler, logits, row_ids=[0], positions={})\n"
_STEP = "class GenerationBatch:\n    def _step(self):\n        return {}\n"


@pytest.mark.parametrize("source, draws", [
    (_DRAW + _STEP.format("_sample_with_positions(self.sampler, None, row_ids=[0], positions=[1])"), True),
    (_DRAW + _HELPER.format("positions") + _STEP.format("_sample_batch_tokens(None, self.sampler, positions=[1])"), True),
    (_DRAW + _HELPER.format("None") + _STEP.format("_sample_batch_tokens(None, self.sampler, positions=[1])"), False),
    (_DRAW + _HELPER.format("positions") + _STEP.format("_sample_batch_tokens(None, self.sampler, positions=None)"), False),
])
def test_a_batch_draws_by_position_through_the_release_helper(tmp_path, source, draws):
    from unsloth_zoo.mlx import generate

    path = tmp_path / "batch_shape.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(f"batch_shape_{abs(hash(source))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert generate._draws_by_position(module.GenerationBatch, "_step") is draws


_ADMIT = "class BatchGenerator:\n    def {}(self):\n        return {}('PromptProcessingBatch', None)\n"


@pytest.mark.parametrize("method, override, open_", [
    ("_next", "_generate_module_override", True),
    ("_prefill_step", "_generate_module_override", True),
    ("_prefill_step", "getattr", False),
])
def test_a_row_cache_seam_is_read_where_the_release_admits_prompts(tmp_path, method, override, open_):
    from unsloth_zoo.mlx import generate

    path = tmp_path / f"admit_{method}_{override}.py"
    path.write_text(_ADMIT.format(method, override))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (generate._row_prefill_surface_gap(module) is None) is open_


@pytest.mark.parametrize("steps, chunks", [
    ((2048, 2048, 2048), [2048, 952]),  # chunks on the checkpoint grid are left alone
    ((256, 2048, 2048), [256, 1792, 952]),  # mlx-vlm 0.7.12 lifts its 256 cap once peers stop decoding
    ((4096, 4096), [2048, 952]),
])
def test_a_row_prefill_chunk_ends_at_a_checkpoint_it_would_step_over(steps, chunks):
    from unsloth_zoo.mlx import generate

    class Prompt:
        def __init__(self, prompt_kwargs, uids, warm_cache=None):
            self.prefill_step_size, self.prompt_cache, self.left = None, warm_cache, 3000

        def prompt_step(self):
            n = min(self.prefill_step_size, self.left)
            self.left -= n
            return n

    banked = []
    row = types.SimpleNamespace(reopen=None, cache="cache", prefix=0, lengths={2048, 3000}, quantize=None, step=None,
                                checkpoint=lambda length, cache: banked.append(length))
    batch = generate._row_prefill_batch_class(Prompt)(prompt_kwargs={generate._ROW_PREFILL_KEY: row}, uids=[0])
    done = []
    for step in steps:
        if batch.left:
            batch.prefill_step_size = step
            done.append(batch.prompt_step())
            assert batch.prefill_step_size == step
    assert done == chunks and banked == [2048, 3000]


@pytest.mark.parametrize("lengths, pinned, chunks", [
    (range(1, 3001), None, [256, 2048, 695]),  # dense: every chunk end is a checkpoint, so none is split
    ({2048, 2999}, None, [256, 1792, 951]),
    # A configured step outlasts mlx-vlm 0.7.12's 256 resize while peers decode.
    ({2048, 2999}, 2048, [2048, 951]),
])
def test_a_row_prefill_chunk_ending_on_a_checkpoint_is_left_whole(lengths, pinned, chunks):
    from unsloth_zoo.mlx import generate

    class Prompt:  # mlx-vlm's sizing: min(step, remaining - 1), the last token held back
        def __init__(self, prompt_kwargs, uids, warm_cache=None):
            self.prefill_step_size, self.prompt_cache = None, warm_cache
            self._inputs_embeds = types.SimpleNamespace(shape=(1, 3000))

        def prompt_step(self):
            left = self._inputs_embeds.shape[1]
            n = min(self.prefill_step_size, left - 1)
            self._inputs_embeds = types.SimpleNamespace(shape=(1, left - n))
            return n

    banked = []
    row = types.SimpleNamespace(reopen=None, cache="cache", prefix=0, lengths=lengths, quantize=None, step=pinned,
                                checkpoint=lambda length, cache: banked.append(length))
    batch = generate._row_prefill_batch_class(Prompt)(prompt_kwargs={generate._ROW_PREFILL_KEY: row}, uids=[0])
    done = []
    for step in (256, 2048, 2048):
        if batch._inputs_embeds.shape[1] > 1:
            batch.prefill_step_size = step
            done.append(batch.prompt_step())
            assert batch.prefill_step_size == step
    ends = [sum(chunks[:i + 1]) for i in range(len(chunks))]
    assert done == chunks and banked == [end for end in ends if end in lengths]


_EXTRACT_0711 = """\
class BatchKVCache:
    def extract(self, idx):
        cache = KVCache()
        padding = self.left_padding[idx].item()
        cache.keys = mx.contiguous(self.keys[idx : idx + 1, :, padding : self._idx])
        cache.values = mx.contiguous(self.values[idx : idx + 1, :, padding : self._idx])
        cache.offset = cache.keys.shape[2]
        return cache
"""
_EXTRACT_0712 = _EXTRACT_0711.replace("        padding =", """\
        batch_size = self.offset.size
        if idx < 0:
            idx += batch_size
        if idx < 0 or idx >= batch_size:
            raise IndexError("BatchKVCache row index out of range")
        if self.keys is None:
            return cache
        padding =""")


@pytest.mark.parametrize("source", [_EXTRACT_0711, _EXTRACT_0712], ids=["0.7.11", "0.7.12"])
def test_the_row_invariant_attention_contract_takes_each_release_extract(tmp_path, source):
    from unsloth_zoo.mlx import inference

    path = tmp_path / f"extract_{abs(hash(source))}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    accepted = inference._INVARIANT_ATTENTION_CONTRACT["mlx_vlm.models.cache"]["BatchKVCache.extract"]
    assert inference._ast_fingerprint(module.BatchKVCache.extract) in accepted


def test_contract_fingerprints_ignore_how_python_3_10_unparses(monkeypatch):
    from unsloth_zoo.mlx import inference

    texts = ("def f(x):\n    a, (b, c) = x\n    for i, (j, k) in x:\n        g = lambda: i",
             "def f(x):\n    (a, (b, c)) = x\n    for (i, (j, k)) in x:\n        g = lambda : i",
             "def f(x):\n    a, (b, c) = x\n    for i, (j, k) in x:\n        g = lambda: j")
    fingerprints = []
    for text in texts:
        monkeypatch.setattr(inference.ast, "unparse", lambda node, text = text: text)
        inference._ast_fingerprint.cache_clear()
        fingerprints.append(inference._ast_fingerprint(test_contract_fingerprints_ignore_how_python_3_10_unparses))
    inference._ast_fingerprint.cache_clear()
    assert fingerprints[0] == fingerprints[1] != fingerprints[2]


def test_a_gemma_batch_adds_no_bos_when_either_chat_template_writes_it():
    from unsloth_zoo.mlx.generate import vlm_batch_adds_special_tokens

    model = types.SimpleNamespace(config = types.SimpleNamespace(model_type = "gemma3"))
    tokenizer = types.SimpleNamespace(chat_template = None)
    processor = types.SimpleNamespace(chat_template = None, tokenizer = tokenizer)
    assert vlm_batch_adds_special_tokens(model, processor)
    tokenizer.chat_template = "{{ bos_token }}{{ messages[0].content }}"
    assert not vlm_batch_adds_special_tokens(model, processor)
    processor.chat_template, tokenizer.chat_template = tokenizer.chat_template, None
    assert not vlm_batch_adds_special_tokens(model, processor)
    model.config.model_type = "llama"
    assert vlm_batch_adds_special_tokens(model, processor)
    rule = getattr(importlib.import_module("mlx_vlm.utils"), "should_add_special_tokens", None)
    for model.config.model_type in ("laguna", "nanbeige") if callable(rule) else ():
        assert vlm_batch_adds_special_tokens(model, processor) == rule(model.config.model_type, processor)


def test_a_vision_stream_runs_the_prefill_with_the_fewest_tokens_left():
    from unsloth_zoo.mlx.generate import _schedules_prefill

    def prompt(uid, left):
        return types.SimpleNamespace(uids = [uid], _inputs_embeds = types.SimpleNamespace(shape = (1, left, 4)))

    def queued(uid, ids, columns = None):
        embeds = None if columns is None else types.SimpleNamespace(shape = (1, columns, 4))
        return (uid, [1] * ids, 5, {"inputs_embeds": embeds} if embeds else {})

    session = _vlm_session(prefill_batch_size = 1)
    long, short = prompt(0, 6000), prompt(1, 100)
    gen = session.generator = types.SimpleNamespace(
        _prompt_batch = long, _unprocessed_sequences = [queued(1, 100)], _generation_batch = [],
        completion_batch_size = 4, apc = None)
    assert _schedules_prefill(gen, session.adapter.defaults)
    assert not _schedules_prefill(gen, GenerationDefaults(prefill_batch_size = 2))
    session._schedule_prefill()
    assert (gen._prompt_batch, session._parked) == (None, [long])  # mlx-vlm admits the short row
    # mlx-vlm 0.7.12 queues rows as they arrive; the shortest still goes first.
    gen._prompt_batch, session._parked = None, []
    gen._unprocessed_sequences = [queued(4, 5000), queued(5, 20, columns = 300), queued(1, 100)]
    session._schedule_prefill()
    assert [sequence[0] for sequence in gen._unprocessed_sequences] == [1, 5, 4]
    gen._prompt_batch, session._parked, gen._unprocessed_sequences = None, [long], [queued(1, 100)]
    gen._prompt_batch, gen._unprocessed_sequences = short, []
    session._schedule_prefill()
    assert gen._prompt_batch is short
    gen._prompt_batch, gen._generation_batch = None, [1]
    session._schedule_prefill()
    assert (gen._prompt_batch, session._parked) == (long, [])
    # A row's media can expand past its ids; it is ranked by the columns it will prefill.
    gen._prompt_batch, gen._unprocessed_sequences = prompt(2, 100), [queued(3, 20, columns = 276)]
    session._schedule_prefill()
    assert gen._prompt_batch.uids == [2]
    gen._prompt_batch, gen._unprocessed_sequences = long, [queued(1, 100)]
    # Parked rows hold completion slots that mlx-vlm's admission does not count.
    gen.completion_batch_size = 2
    session._schedule_prefill()
    assert gen._prompt_batch is long
    # One parked as often as there are slots runs to its end, before any queued row.
    gen._generation_batch, gen.completion_batch_size = [], 4
    for _ in range(3):
        session._schedule_prefill()
        assert (gen._prompt_batch, session._parked) == (None, [long])
        gen._unprocessed_sequences = []  # admitted and prefilled
        session._schedule_prefill()
        assert gen._prompt_batch is long
        gen._unprocessed_sequences = [queued(1, 100)]
    session._schedule_prefill()
    assert gen._prompt_batch is long
    gen._prompt_batch, session._parked = short, [long]
    session._schedule_prefill()
    assert (gen._prompt_batch, session._parked) == (long, [short])
    assert session._withdraw(1) and session._parked == []


def test_a_vision_row_hands_its_own_cache_back_as_it_leaves(monkeypatch):
    from unsloth_zoo.mlx.generate import _RowPrefill

    class Batch:
        def __init__(self, uids): self.uids, self.prompt_cache = list(uids), [types.SimpleNamespace(extract = lambda i: i), "own"]
        def filter(self, keep): self.uids = [self.uids[i] for i in keep]

    class State:
        open = checkpoint = lambda *a: None
        def retire(self, take): handed.append(take())

    handed, session = [], _vlm_session()
    monkeypatch.setattr(session, "_resume", lambda request, ids, kwargs: (
        request.prompt_cache_state and _RowPrefill([], 0, None, frozenset()), ids, kwargs))
    plain = types.SimpleNamespace(open = State.open, checkpoint = State.checkpoint)
    for state in (State(), State(), plain, State()):
        session.add(GenerationRequest(prompt = "ab", prompt_cache_state = state))
    session._retire(3)
    session.generator._generation_batch = batch = Batch(range(4))
    session._hand_back_rows()
    batch.filter([0, 2])
    assert handed == [[1, "own"]] and batch.uids == [0, 2]  # each row by its own index, once
    session.generator._generation_batch = batch = Batch([0, 2])  # mlx-vlm replaced it
    assert session._withdraw(0) is True and session.generator.removed[-1] == 0
    batch.filter([1])
    assert handed == [[1, "own"], [0, "own"]] and not session._retiring


def test_a_resumed_vision_row_is_freed_without_the_cycle_collector(monkeypatch):
    import gc
    import weakref
    from unsloth_zoo.mlx import generate

    reopened, state = [], types.SimpleNamespace(open = lambda ids: None, checkpoint = lambda n, cache: None)
    session = _vlm_session(prefill_batch_size = 1)
    monkeypatch.setattr(generate, "row_prompt_cache_unavailable_reason", lambda: None)
    monkeypatch.setattr(generate, "_install_row_prefill_batch", lambda module: None)
    monkeypatch.setattr(session.adapter, "batch_module", None, raising = False)
    monkeypatch.setattr(session, "_open_row", lambda *a: generate._RowPrefill([], 0, None, frozenset()))
    monkeypatch.setattr(session, "_reopen", lambda *a: reopened.append(a) or a[-1])
    row, _, _ = session._resume(GenerationRequest(prompt = "ab", prompt_cache_state = state), [1, 2], {})

    class Prompt:
        def __init__(self, prompt_kwargs, uids, warm_cache = None): pass

    generate._row_prefill_batch_class(Prompt)(prompt_kwargs = {generate._ROW_PREFILL_KEY: row}, uids = [0])
    assert reopened[0][-2] is row  # the hook is handed the row it reopens
    ref = weakref.ref(row)
    reopened.clear()
    collecting = gc.isenabled()
    gc.disable()
    try:
        del row
        assert ref() is None
    finally:
        if collecting:
            gc.enable()
        session.close()


def test_a_batch_s_last_leaving_row_is_handed_views_of_its_own_buffers(monkeypatch):
    import numpy as np
    from unsloth_zoo.mlx.generate import _row_cache

    module = types.ModuleType("fake_mlx_vlm_cache")

    class KVCache:
        def __init__(self):
            self.keys = self.values = None
            self.offset = 0

        def extract(self, index): raise AssertionError("extract copies")

    class BatchKVCache(KVCache):
        pass

    for cls in (KVCache, BatchKVCache):
        cls.__module__ = module.__name__
        setattr(module, cls.__name__, cls)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    buffer = np.arange(2 * 12 * 3).reshape(1, 2, 12, 3)
    batch = BatchKVCache()
    batch.keys = batch.values = buffer
    batch.left_padding, batch._idx = np.array([2]), 9
    (view,) = _row_cache([batch], 0)
    assert type(view) is KVCache and view.offset == 7
    assert np.shares_memory(view.keys, buffer) and (view.keys == buffer[:, :, 2:9]).all()
    # With rows staying behind, a view would pin the whole batch buffer after filter reallocates theirs.
    batch.keys = batch.values = np.concatenate([buffer, buffer])
    batch.left_padding = np.array([2, 0])
    with pytest.raises(AssertionError, match="extract copies"):
        _row_cache([batch], 0)


def test_a_vision_row_hears_each_prefill_chunk_once_it_has_run(monkeypatch):
    import mlx.core as mx
    from unsloth_zoo.mlx import generate

    class Prompt:  # mlx-vlm's PromptProcessingBatch: one async chunk per prompt_step
        def __init__(self, uids, columns):
            self.uids, self.prompt_cache = uids, [types.SimpleNamespace(state=f"cache {uids}")]
            self._inputs_embeds = types.SimpleNamespace(shape=(1, columns, 4))
        def prompt_step(self):
            left = self._inputs_embeds.shape[1]
            n = min(4, left - 1)
            order.append(("chunk", self.uids[0]))
            self._inputs_embeds = types.SimpleNamespace(shape=(1, left - n, 4))
            return n

    public = types.SimpleNamespace(PromptProcessingBatch=Prompt)
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate", public)
    order = []
    monkeypatch.setattr(mx, "eval", lambda marker: order.append("wait"))

    class Generator(_OpenVLMGenerator):
        @property
        def has_work(self):
            return True
        def next(self):
            events = [types.SimpleNamespace(uid=uid, token=1, finish_reason=None if left else "length",
                                            token_logprob=-0.1) for uid, left in self.left.items()]
            self.left = {uid: left - 1 for uid, left in self.left.items() if left}
            batch = self._prompt_batch
            if batch is None and len(self.built) < len(self.inserted):
                uid = len(self.built)
                batch = self._prompt_batch = public.PromptProcessingBatch(uids=[uid], columns=(6, 14, 9)[uid])
                self.built.append(batch)
            if batch is not None and batch._inputs_embeds.shape[1] > 1:
                batch.prompt_step()
            elif batch is not None:
                self._prompt_batch, self.left[batch.uids[0]] = None, 2
            return [], events

    session = _vlm_session(Generator, prefill_batch_size=1)
    session.generator.built, session.generator.left, session.generator.completion_batch_size = [], {}, 4
    session.generator._generation_batch = type("Decoding", (), {"uids": [], "__len__": lambda self: len(self.uids)})()
    session.adapter.batch_module = types.SimpleNamespace(PromptProcessingBatch=Prompt)
    quiet = session.add(GenerationRequest(prompt="ab", prompt_progress=lambda *done: order.append(("quiet", done)) or 1 / 0))
    loud = session.add(GenerationRequest(prompt="cd", prompt_progress=lambda *done: order.append(("loud", done))))
    finished = []
    with pytest.warns(UserWarning, match="its row reports no more progress"):
        while session.rows_in_flight:
            for event in list(session.step()):
                order.append(("token", event.index))
                finished += [event.index] if event.result else []
    assert finished == [quiet, loud]
    told = lambda n: [("token", quiet), ("chunk", loud), "wait", ("loud", (n, 14, 0))]
    assert order == [("chunk", quiet)] * 2 + ["wait", ("quiet", (4, 6, 0)), ("chunk", loud), *told(4), *told(8),
                                              *told(12), "wait", ("loud", (13, 14, 0)), *[("token", loud)] * 3]
    assert session._progress == {} and session._prefilling == ()
    cancelled = session.add(GenerationRequest(prompt="ef", prompt_progress=lambda *progress: order.append(progress)))
    assert list(session.step()) == [] and session._prefilling
    # A failing step still tells the last chunk; an unread int8 chunk is rolled back as its row fails or leaves.
    monkeypatch.setattr(generate, "_roll_back_int8", lambda *held: order.append(held[2]))
    held = lambda: setattr(session.generator._prompt_batch, "_unsloth_int8_held", ("checks", [], "state", {}))
    with monkeypatch.context() as failing, pytest.raises(ZeroDivisionError):
        held() or failing.setattr(session._cache_materializer, "next", lambda: 1 / 0) or list(session.step())
    assert order[-2:] == [(4, 9, 0), "state"] and held() is None
    assert session.cancel(cancelled) and session._prefilling == () and order.pop() == order.pop() == "state"
    session.add(GenerationRequest(prompt="gh"))
    assert list(session.step()) == [] and session._prefilling == ()


def test_a_vision_request_preparing_unlike_the_batch_s_others_cannot_join():
    """A key only some rows carry cannot be merged into a batch-wide keyword."""
    session = _vlm_session()
    plain = session.adapter.model.get_input_embeddings
    assert session.add(GenerationRequest(prompt = "abc")) == 0
    def with_positions(input_ids, *a, **k):
        out = plain(input_ids, *a, **k).to_dict()
        return types.SimpleNamespace(
            to_dict = lambda: {**out, "position_ids": "P"})
    session.adapter.model.get_input_embeddings = with_positions
    with pytest.raises(ValueError, match = "unlike the batch's other requests"):
        session.add(GenerationRequest(prompt = "de"))
    assert (session.rows_in_flight, len(session.generator.inserted)) == (1, 1)
    session.adapter.model.get_input_embeddings = plain
    assert session.add(GenerationRequest(prompt = "fg")) == 1


@pytest.mark.parametrize("last, reason, kept", [(2, "stop", [1, 3]), (4, "length", [1, 3, 4])])
def test_a_vision_row_s_events_report_each_sampled_id_once(last, reason, kept):
    """Including a stop id, which can close the reply's markup for a caller decoding ids itself."""
    session = _vlm_session()
    session.add(GenerationRequest(prompt = "ab"))
    sampled = [(1, None), (3, None), (last, reason)]
    events = [event for token, finish in sampled for event in session._consume(
        types.SimpleNamespace(uid = 0, token = token, finish_reason = finish, token_logprob = -0.5))]
    assert [event.token_ids for event in events] == [(1,), (3,), (last,)]
    assert events[-1].result.token_ids == kept


def _splicing_embeddings(spliced):
    """An embedding that, as FastVLM does, fills ``spliced`` more columns than its ids."""
    def embed(input_ids, *a, **k):
        rows = input_ids.tolist()
        embeds = types.SimpleNamespace(shape = (len(rows), len(rows[0]) + spliced, 4))
        return types.SimpleNamespace(inputs_embeds = embeds, to_dict = lambda: {"inputs_embeds": embeds})
    return embed


@pytest.mark.parametrize("spliced", [0, 255])
def test_a_vision_row_charges_the_columns_its_media_was_spliced_into(spliced):
    session = _vlm_session()
    session.adapter.model.get_input_embeddings = _splicing_embeddings(spliced)
    session.add(GenerationRequest(prompt = "abc"))
    events = list(session._consume(
        types.SimpleNamespace(uid = 0, token = 2, finish_reason = "stop", token_logprob = -0.5)))
    assert events[-1].result.prompt_token_count == 3 + spliced


@pytest.mark.parametrize("spliced", [0, 255])
def test_a_prefill_chunk_charges_the_columns_its_media_was_spliced_into(spliced):
    import numpy as np
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter

    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults, adapter.per_row_prompt_kwargs = GenerationDefaults(), True
    adapter.processor = types.SimpleNamespace(tokenizer = _CriteriaTokenizer())
    adapter.constructor_params = {"prefill_batch_size", "completion_batch_size", "sampler"}
    inputs = {"input_ids": np.array([[1, 2, 3]]),
              "attention_mask": types.SimpleNamespace(sum = lambda axis: np.array([3]))}
    adapter.prepare_inputs = lambda *a, **k: dict(inputs)
    adapter.make_sampler = lambda **k: object()
    adapter._add_special_tokens = lambda: True
    adapter._drive = lambda *a, **k: iter(
        [GenerationEvent(index = row, result = (k["prompt_token_counts"] or [k["prompt_token_count"]] * len(a[2]))[row])
         for row in a[2]])
    adapter._split_prompt_kwargs = lambda kw, n: [{}] * n
    adapter._wired_limit = contextlib.nullcontext
    adapter._chunked_prefill_kwargs = lambda **kw: {}
    adapter.model = types.SimpleNamespace(
        config = types.SimpleNamespace(image_token_index = 9), language_model = object(),
        get_input_embeddings = _splicing_embeddings(spliced))
    adapter.generator_type = lambda *a, **k: _vlm_stub(events = [[(0, 1, "stop")]])(*a[:2])
    assert [event.result for event in adapter._run_chunk([GenerationRequest(prompt = "p")], [0])] == [3 + spliced]
    del inputs["attention_mask"]
    assert [event.result for event in adapter._run_chunk([GenerationRequest(prompt = "p")], [0])] == [3 + spliced]
    # One shared prefill serves every reply to the same prompt, and each is charged its columns.
    adapter.defaults, shared = GenerationDefaults(share_prompt_prefill = True), {}
    replies = [GenerationRequest(prompt_token_ids = (1, 2, 3), vision_inputs = shared)] * 2
    events = adapter._run_chunk(replies, [0, 1])
    assert [event.result for event in events] == [3 + spliced] * 2
    adapter.defaults = GenerationDefaults()
    # Padded rows may be stripped and re-padded unevenly, so they keep their id counts.
    inputs["attention_mask"] = types.SimpleNamespace(sum = lambda axis: np.array([2]))
    assert [event.result for event in adapter._run_chunk([GenerationRequest(prompt = "p")], [0])] == [2]
    inputs.update(input_ids = np.array([[1, 2, 3], [0, 4, 5]]),
                  attention_mask = types.SimpleNamespace(sum = lambda axis: np.array([3, 2])))
    events = adapter._run_chunk([GenerationRequest(prompt = "p")] * 2, [0, 1])
    assert [event.result for event in events] == [3, 2]
    inputs.update(input_ids = np.array([[0, 4, 5], [1, 2, 3]]),
                  attention_mask = types.SimpleNamespace(sum = lambda axis: np.array([2, 3])))
    events = adapter._run_chunk([GenerationRequest(prompt = "p")] * 2, [0, 1])
    assert [event.result for event in events] == [2, 3]
    # Unpadded rows holding as many placeholders each fill the embedded width; rows that differ keep their ids.
    def pair(ids):
        inputs.update(input_ids = np.array(ids), attention_mask = types.SimpleNamespace(sum = lambda axis: np.array([3, 3])))
        return [event.result for event in adapter._run_chunk([GenerationRequest(prompt = "p")] * 2, [0, 1])]

    assert pair([[1, 9, 3], [4, 9, 5]]) == [3 + spliced] * 2
    del inputs["attention_mask"]
    assert [event.result for event in adapter._run_chunk([GenerationRequest(prompt = "p")] * 2, [0, 1])] == [3 + spliced] * 2
    assert pair([[1, 9, 3], [4, 5, 6]]) == pair([[1, 2, 3], [4, 9, 6]]) == [3, 3]
    # Prepared vision inputs group by layout, not values, so their rows may splice unevenly too.
    prepared = [GenerationRequest(prompt_token_ids = ids, vision_inputs = {}) for ids in ((1, 9, 3), (4, 9, 5))]
    assert [event.result for event in adapter._run_chunk(prepared, [0, 1])] == [3, 3]
    adapter.model.config.image_token_index = None
    assert pair([[1, 9, 3], [4, 9, 5]]) == [3, 3]
    inputs.update(input_ids = np.array([[1, 9, 3]]), attention_mask = types.SimpleNamespace(sum = lambda axis: np.array([3])))
    assert [event.result for event in adapter._run_chunk([GenerationRequest(prompt = "p")], [0])] == [3 + spliced]


@pytest.mark.parametrize("spliced, prefix, prepared", [(0, 0, False), (255, 0, False), (0, 2, True)])
def test_a_speculative_row_charges_the_columns_its_media_was_spliced_into(spliced, prefix, prepared):
    import numpy as np
    from unsloth_zoo.mlx import generate

    adapter = _vlm_adapter()
    adapter.model.get_input_embeddings = _splicing_embeddings(spliced)

    class ProcessorIDs(np.ndarray):
        def tolist(self):
            pytest.fail("prompt admission must use a bulk host conversion")

    ids = [7, 2, 9]
    adapter._prompt_inputs = lambda rows: {"input_ids": np.array([ids]).view(ProcessorIDs)}

    def admit(model, pending, input_ids, *a, **k):
        assert pending.prompt == ids
        np.testing.assert_array_equal(input_ids, [ids[prefix:]])
        model.get_input_embeddings(np.asarray(input_ids))
        return types.SimpleNamespace(pending = 7, max_tokens = 1, cache = []), -0.1

    session = object.__new__(generate._SpeculativeBatchSession)
    session.__dict__.update(
        adapter = adapter, speculative = types.SimpleNamespace(admit = admit),
        tokenizer = adapter.processor.tokenizer, stop_tokens = frozenset(), _next_row = 0,
        _pending = {}, _drawn = {}, _resume = lambda *a: prefix)
    request = GenerationRequest(prompt_token_ids = ids) if prepared else GenerationRequest(prompt = "abc")
    assert session.add(request) == 0
    assert session._pending[0].prompt_token_count == 3 + spliced


def test_a_vision_row_given_token_ids_prefills_exactly_those_ids():
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter
    session = _vlm_session()
    session.adapter.prepare_inputs = lambda *a, **k: pytest.fail("processed")
    assert session.add(GenerationRequest(prompt_token_ids = (7, 8, 9))) == 0
    assert session.generator.inserted[0][0] == [[7, 8, 9]]
    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.processor = types.SimpleNamespace(tokenizer = _CharTokenizer())
    rows = [GenerationRequest(prompt_token_ids = (1, 2)), GenerationRequest(prompt_token_ids = (3, 4))]
    assert adapter._group_key(rows[0]) != adapter._group_key(GenerationRequest(prompt = "ab"))
    inputs = _VLMBatchAdapter._prompt_inputs(adapter, rows)
    assert [inputs[k].tolist() for k in ("input_ids", "attention_mask")] == [[[1, 2], [3, 4]], [[1, 1]] * 2]


def test_a_vision_row_s_clips_reach_the_processor_in_order_and_group_only_with_the_same_clips():
    from dataclasses import replace
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter, _validate_vlm_requests
    rows = _validate_vlm_requests([
        GenerationRequest(prompt = "ab", videos = [pathlib.Path("a.mp4"), "b.mp4"], fps = 0.5),
        GenerationRequest(prompt = "cd", videos = ["c.mp4"], fps = 0.5),
    ], GenerationDefaults())
    assert [row.videos for row in rows] == [("a.mp4", "b.mp4"), ("c.mp4",)]
    with pytest.raises(ValueError, match = "text models accept text prompts only"):
        _validate_text_requests([GenerationRequest(prompt = "p", videos = ["a.mp4"])], GenerationDefaults())
    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.processor = types.SimpleNamespace(tokenizer = _CharTokenizer())
    adapter.model, adapter._add_special_tokens = None, lambda: False
    seen = []
    adapter.prepare_inputs = lambda processor, **k: seen.append(k) or {}
    _VLMBatchAdapter._prompt_inputs(adapter, rows)
    _VLMBatchAdapter._prompt_inputs(adapter, [replace(rows[1], fps = None)])
    _VLMBatchAdapter._prompt_inputs(adapter, [GenerationRequest(prompt = "ab")])
    assert (seen[0]["videos"], seen[0]["fps"]) == (["a.mp4", "b.mp4", "c.mp4"], 0.5)
    assert (seen[1]["videos"], "fps" in seen[1]) == (["c.mp4"], False)
    assert not {"videos", "fps"} & set(seen[2])
    key = adapter._group_key
    assert key(rows[0]) == key(replace(rows[0], prompt = "xy"))
    for other in (replace(rows[0], videos = ("a.mp4", "c.mp4")), replace(rows[0], fps = 1.0),
                  GenerationRequest(prompt = "ab")):
        assert key(rows[0]) != key(other)


@pytest.mark.parametrize("request_, error, match", [
    (GenerationRequest(prompt_token_ids = (1,), videos = ["a.mp4"]), ValueError, "token ids with media"),
    (GenerationRequest(prompt = "p", videos = ["a.mp4"], audio = "a.wav"), ValueError, "audio with other media"),
    (GenerationRequest(prompt = "p", videos = "a.mp4"), TypeError, "sequence of clip paths"),
    (GenerationRequest(prompt = "p", videos = ["a.mp4"], fps = 0), ValueError, "fps must be positive"),
])
def test_a_vision_row_s_clips_are_refused_where_no_batch_can_read_them(request_, error, match):
    from unsloth_zoo.mlx import generate
    with pytest.raises(error, match = match):
        generate._validate_vlm_requests([request_], GenerationDefaults())


def test_a_processor_is_shown_its_own_row_s_history_from_its_own_offset():
    """Rows rarely share a prompt length, so each latches its own offset."""
    from unsloth_zoo.mlx.generate import _row_processors

    adapter = _vlm_adapter()
    shown = [[], []]
    rows = adapter._row_logits_processors([
        GenerationRequest(prompt = "p", logits_processors = [_pin(7, seen)])
        for seen in shown
    ])
    for processor, history in zip(rows, ([1, 2, 3], [1, 2, 3, 4, 5, 6, 7])):
        _shows(processor[0], history)
    assert shown == [[[3]], [[7]]]

    alone = []
    processor, = _row_processors(
        GenerationRequest(prompt = "p", logits_processors = [_pin(7, alone)])
    )
    # A prompt of five, then one sampled token, then a second.
    for history in ([1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7]):
        _shows(processor, history)
    assert alone == [[5], [5, 6], [5, 6, 7]]


@pytest.mark.parametrize("carrying", (0, 1))
def test_a_text_row_carries_its_own_logits_processors_into_the_batch(monkeypatch, carrying):
    """The text path admits rows one at a time too, and each keeps its own list."""
    seen = []

    class _Recording(_OpenBatchGenerator):
        def insert(self, prompts, max_tokens = None, samplers = None,
                   logits_processors = None):
            seen.append(logits_processors)
            return super().insert(prompts, max_tokens, samplers, logits_processors)

    lists = [None, None]
    lists[carrying] = [_pin(7)]
    stream = _open_stream(monkeypatch, generator_type = _Recording, max_tokens = 4)
    try:
        for processors in lists:
            stream.add(GenerationRequest(
                prompt_token_ids = [9], max_tokens = 4, logits_processors = processors,
            ))
    finally:
        stream.close()
    assert seen[1 - carrying] == [[]]
    assert [_shows(processor, [4, 5, 6]) for processor in seen[carrying][0]] == [7]

def test_only_an_mlx_lm_image_model_s_text_batch_takes_an_image_row(monkeypatch):
    image_row = GenerationRequest(prompt = "p", image = "a.png")
    assert _validate_text_requests([image_row], GenerationDefaults(), True) == [image_row]
    for images, kwargs in ((False, {"prompt": "p", "image": 1}), (True, {"prompt_token_ids": [1], "image": 1}),
                           (True, {"prompt": "p", "audio": 1})):
        with pytest.raises(ValueError, match = "media|token ids"):
            _validate_text_requests([GenerationRequest(**kwargs)], GenerationDefaults(), images)
    with contextlib.closing(_open_stream(monkeypatch)) as stream, pytest.raises(ValueError, match = "media"):
        stream.add(image_row)


def test_stream_batch_checks_the_defaults_type_before_reading_stop_strings():
    with pytest.raises(TypeError, match="must be GenerationDefaults"):
        stream_batch(object(), object(), [], defaults = {"stop_strings": ()})
    with pytest.raises(ValueError, match="cannot apply stop_strings"):
        stream_batch(object(), object(), [],
                     defaults = GenerationDefaults(stop_strings = ("X",)))


def test_kv_quant_controls_are_refused_before_they_reach_a_cache():
    assert [type(pytest.raises((TypeError, ValueError), GenerationDefaults, **kw).value) for kw in ({"kv_bits": True}, {"kv_bits": float("nan")}, {"kv_bits": float("inf")}, {"kv_group_size": True}, {"kv_group_size": -1}, {"kv_quant_scheme": 3}, {"quantized_kv_start": -1}, {"prefill_step_size": True}, {"prefill_step_size": 0})] == [TypeError, ValueError, ValueError, TypeError, ValueError, TypeError, ValueError, TypeError, ValueError] and GenerationDefaults(kv_bits = 4.5, kv_group_size = 32, kv_quant_scheme = "turboquant", quantized_kv_start = 0).kv_bits == 4.5  # noqa: E501


def test_the_preflight_refuses_defaults_every_add_would():
    from unsloth_zoo.mlx.generate import stream_unavailable_reason
    assert all(m in stream_unavailable_reason(types.SimpleNamespace(**model), object(), defaults = GenerationDefaults(**kw)) for model, kw, m in (({}, {"kv_bits": 8}, "not forwarded"), ({"_is_vlm_model": True, "language_model": object()}, {"max_kv_size": 64}, "max_kv_size"), ({"_is_vlm_model": True, "language_model": object()}, {"prefill_batch_size": 4, "completion_batch_size": 2}, "must not exceed")))  # noqa: E501


def test_speculative_vision_rows_stop_on_the_callers_ids_and_audio_refuses_them(monkeypatch):
    from unsloth_zoo.mlx import generate, speculative
    monkeypatch.setattr(speculative, "install_speculative_seam", lambda: None)
    monkeypatch.setattr(speculative, "SpeculativeEngine", lambda *a, **k: None)
    adapter = dict(processor=types.SimpleNamespace(tokenizer=_CriteriaTokenizer()), model=None, _wired_limit=contextlib.nullcontext)
    assert [generate._SpeculativeBatchSession(types.SimpleNamespace(**adapter, defaults=GenerationDefaults(stop_token_ids=stops)), types.SimpleNamespace(controller=None, drafter=None)).stop_tokens for stops in ((5, 7), ())] == [{5, 7}, set()]
    assert pytest.raises(ValueError, generate._validate_vlm_requests, [GenerationRequest(prompt="p", audio="a.wav")], GenerationDefaults(stop_token_ids=(5,))).match("omit stop_token_ids")


def test_a_cache_with_model_specific_state_refuses_a_quantized_batch_before_it_starts():
    from unsloth_zoo.mlx.generate import stream_unavailable_reason

    _SideCache = type("_SideCache", (), {"to_batch": lambda self, left_padding: self})
    caches = [object(), _SideCache(), object()]
    model = types.SimpleNamespace(_is_vlm_model = True, language_model = types.SimpleNamespace(make_cache = lambda: list(caches)))  # noqa: E501
    gap = lambda **kw: stream_unavailable_reason(model, object(), defaults = GenerationDefaults(kv_bits = 8, **kw)) or ""  # noqa: E501,E731
    assert "cannot quantize across a batch" in gap()
    assert "kv_quant_scheme would be dropped" in gap(kv_quant_scheme = "bogus")  # refused before the cache is looked at
    caches[1], caches[2] = caches[2], caches[1]  # only in the last layer, which stays unquantized
    assert "cannot quantize" not in gap()


def test_a_prefill_batch_charges_each_row_its_own_prompt_and_not_the_padded_width():
    from unsloth_zoo.mlx.generate import _VLMBatchAdapter, _unpadded_lengths

    adapter = _VLMBatchAdapter.__new__(_VLMBatchAdapter)
    adapter.defaults = GenerationDefaults()
    adapter.processor = types.SimpleNamespace(tokenizer = _CharTokenizer())
    generator = _vlm_stub(events = [[(0, 3, "stop"), (1, 3, "stop")]])(object(), object())
    mask = types.SimpleNamespace(sum = lambda axis: {-1: types.SimpleNamespace(tolist = lambda: [1.0, 11.0])}[axis])  # noqa: E501
    results = _results(adapter._drive(generator, [0, 1], [0, 1], prompt_token_counts = _unpadded_lengths(mask)))  # noqa: E501
    assert [r.prompt_token_count for r in results] == [1, 11]


def test_the_fusion_scopes_tolerate_whatever_named_modules_yields():
    # Non-Module stand-ins: the decode scope must skip them, since reading their dict raises TypeError.
    from unsloth_zoo.mlx.inference import (exact_batch_invariant_decode, exact_dilated_depthwise_conv,
                                           exact_padded_row_decode, exact_ple_row_reads, exact_qsa_trim,
                                           exact_speculative_verify,
                                           fused_decode_conv_silu, fused_moe_gate_up, fused_moe_routed_experts,
                                           fused_moe_router, fused_packed_gated_delta, fused_qwen4_decode,
                                           fused_qwen4_prefill, fused_residual_norm, fused_residual_norm_handoff,
                                           fused_verify_attention)
    # _snapshot_training_flags tolerates an entry lacking `training`; a scope that reads it first raises.
    for stub in (types.SimpleNamespace(training = False), types.SimpleNamespace()):
        model = types.SimpleNamespace(
            training = False,
            named_modules = lambda: [("plain", stub)],
        )
        with fused_moe_gate_up(model), fused_decode_conv_silu(model), fused_residual_norm(model), \
                fused_moe_router(model), fused_moe_routed_experts(model), fused_residual_norm_handoff(model), \
                exact_speculative_verify(model), exact_batch_invariant_decode(model), fused_packed_gated_delta(model), \
                fused_verify_attention(model), exact_ple_row_reads(model), exact_qsa_trim(model), \
                exact_dilated_depthwise_conv(model), fused_qwen4_prefill(model), fused_qwen4_decode(model), \
                exact_padded_row_decode(model):
            pass


def test_target_head_precision_scope_preserves_shared_heads_training_and_ownership(monkeypatch):
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():
        pytest.skip("needs real mlx.nn.Module: dict-backed children and the training flag")
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.bits, self.group_size, self.mode = 4, 64, "affine"
            self._unsloth_lane_qmm = True

    target, drafter, head = nn.Module(), nn.Module(), Head()
    target.lm_head = drafter.lm_head = head
    monkeypatch.setattr(inference, "_resolved_bindings", lambda contract: ())
    with inference.target_head_precision(target):
        assert target.lm_head is head and head.training
    head.eval()
    first, second = inference.target_head_precision(target), inference.target_head_precision(target)
    first.__enter__()
    replacement = target.lm_head
    second.__enter__()
    first.__exit__(None, None, None)
    assert target.lm_head is replacement and replacement.base_head is drafter.lm_head is head
    assert not replacement.training and not head.training
    assert tuple(replacement.children()) == ("base_head",)
    second.__exit__(None, None, None)
    assert target.lm_head is drafter.lm_head is head
    foreign = Head()
    with inference.target_head_precision(target):
        target.lm_head = foreign
    assert target.lm_head is foreign and foreign.training


def test_every_inference_scope_is_registered_and_every_generation_path_enters_the_registry(monkeypatch):
    # A scope missing from the registry silently leaves every path native.
    import ast

    from unsloth_zoo.mlx import generate as generate_module, inference, loader
    scopes = {value for name, value in vars(inference).items() if inspect.isfunction(value)
              and name != "inference_scopes" and "_modules" in inspect.signature(value).parameters}
    assert scopes == {scope.enter for scope in inference.INFERENCE_SCOPES}
    entered = []
    monkeypatch.setattr(inference, "INFERENCE_SCOPES", [inference.InferenceScope(
        lambda model, _modules: entered.append((model, _modules)) or contextlib.nullcontext())])
    model = types.SimpleNamespace(training=False, eval=lambda: None, named_modules=lambda: [("", stub)])
    stub = types.SimpleNamespace(training=False)
    with generate_module.generation_mode(model):
        assert entered == [(model, (("", stub),))]
    calls = [node for node in ast.walk(ast.parse(inspect.getsource(loader)))
             if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "inference_scopes"]
    # The loader's generate sites run no speculative verify rounds.
    assert [ast.literal_eval(call.args[1]) for call in calls] == [("vision",), ()]


def _recording_scopes(monkeypatch, entered, *scopes):
    from unsloth_zoo.mlx import inference

    def scope(name, fails = False):
        @contextlib.contextmanager
        def enter(model, *args, _modules):
            assert type(_modules) is tuple   # the one walk every scope shares
            if fails:
                raise RuntimeError(name)
            entered.append((name, args))
            try:
                yield model
            finally:
                entered.append(("exit " + name, ()))
        enter.__name__ = name
        return enter

    monkeypatch.setattr(inference, "INFERENCE_SCOPES", [
        inference.InferenceScope(scope(name, **options.pop("scope", {})), **options) for name, options in scopes])
    return inference.inference_scopes


@pytest.mark.parametrize("call, opt_in, names", [
    (None, None, ["every", "drafted", "vision"]),
    ((), None, ["every"]),
    (("vision", "speculative"), "1", ["every", "drafted", "vision", "opt_in"]),
    ("speculative", "0", ["every", "drafted"]),
    (("a trait this zoo does not know",), "true", ["every"]),
    ("one-shot iterator", None, ["every", "vision"]),
])
def test_inference_scopes_enter_what_the_call_is_served_by_and_opt_in_only_when_switched_on(monkeypatch, call, opt_in, names):
    entered = []
    compose = _recording_scopes(monkeypatch, entered, ("every", {}), ("drafted", {"serves": frozenset({"speculative"})}),
                                ("vision", {"serves": frozenset({"vision", "audio"})}),
                                ("opt_in", {"opt_in": "UNSLOTH_MLX_TEST_SCOPE"}))
    if opt_in is None:
        monkeypatch.delenv("UNSLOTH_MLX_TEST_SCOPE", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_MLX_TEST_SCOPE", opt_in)
    if call == "one-shot iterator":
        call = iter(("vision", "audio"))
    model = types.SimpleNamespace()
    with compose(model, call) as active:
        assert active is model and [name for name, _ in entered] == names
    assert [name for name, _ in entered[len(names):]] == ["exit " + name for name in reversed(names)]


def test_an_open_text_batch_holds_the_scopes_a_batch_is_served_by(monkeypatch):
    entered = []
    _recording_scopes(monkeypatch, entered, ("every", {}), ("batch", {"serves": frozenset({"batch"})}),
                      ("drafted", {"serves": frozenset({"speculative"})}), ("vision", {"serves": frozenset({"vision"})}))
    _open_stream(monkeypatch).close()
    assert [name for name, _ in entered] == ["every", "batch", "exit batch", "exit every"]


@pytest.mark.parametrize("vlm, speculative, call", [
    (False, None, ("batch",)), (True, None, ("batch", "vision")), (True, object(), ("batch", "vision", "speculative"))])
def test_a_batch_stream_describes_its_call_to_generation_mode(monkeypatch, vlm, speculative, call):
    from unsloth_zoo.mlx import generate as module

    seen = []
    session = lambda *args: types.SimpleNamespace(close = lambda: None)
    monkeypatch.setattr(module, "_stream_setup", lambda *args: (vlm, object()))
    monkeypatch.setattr(module, "generation_mode", lambda model, call: seen.append(call) or contextlib.nullcontext())
    for name in ("_generation_cache_hygiene", "_TextBatchSession", "_VLMBatchSession", "_SpeculativeBatchSession"):
        monkeypatch.setattr(module, name, session if name.endswith("Session") else contextlib.nullcontext)
    module.BatchStream(object(), object(), speculative = speculative).close()
    assert seen == [call]


def test_inference_scopes_pass_int8_prefill_only_where_registered_and_report_or_raise_refusals(monkeypatch):
    entered, refused = [], []
    compose = _recording_scopes(monkeypatch, entered, ("first", {"int8_prefill": True}),
                                ("refuses", {"scope": {"fails": True}}), ("last", {}))
    with compose(object(), int8_prefill = False, on_error = lambda name, error: refused.append((name, str(error)))):
        assert entered == [("first", (False,)), ("last", ())] and refused == [("refuses", "refuses")]
    entered.clear()
    with pytest.raises(RuntimeError, match = "refuses"):
        with compose(object()):
            pass  # pragma: no cover
    assert entered == [("first", (None,)), ("exit first", ())]


def _inference_only(monkeypatch, entered):
    from unsloth_zoo.mlx import inference

    compose = _recording_scopes(monkeypatch, entered, ("every", {}), ("drafted", {"serves": frozenset({"speculative"})}),
                                ("int8", {"int8_prefill": True}))
    model = types.SimpleNamespace(training = False, eval = lambda: None, named_modules = lambda: [])
    inference.serve_inference_only(model, int8_prefill = True)
    with compose(model, ("batch", "speculative")):
        pass
    return inference, compose, model


def test_an_inference_only_model_keeps_its_scopes_until_a_generation_needs_others(monkeypatch):
    entered = []
    inference, compose, model = _inference_only(monkeypatch, entered)
    with compose(model, ("vision", "speculative")):
        with compose(model, "speculative"):
            pass
    assert entered == [("every", ()), ("drafted", ()), ("int8", (True,))]
    with compose(model, "batch"):
        with compose(model, "speculative"):
            pass
    names = ["exit int8", "exit drafted", "exit every", "every", "int8",
             "every", "drafted", "int8", "exit int8", "exit drafted", "exit every"]
    assert [name for name, _ in entered[3:]] == names
    inference.serve_inference_only(model, int8_prefill = True)
    assert [name for name, _ in entered[14:]] == ["exit int8", "exit every"]
    with compose(model, "batch"):
        pass
    assert [name for name, _ in entered[16:]] == ["every", "int8"]



def test_an_inference_only_model_enters_scopes_swapping_modules_around_each_generation(monkeypatch):
    from unsloth_zoo.mlx import inference

    entered = []
    compose = _recording_scopes(monkeypatch, entered, ("swaps", {"per_generation": True}), ("kept", {}))
    model = types.SimpleNamespace(training = False, eval = lambda: None, named_modules = lambda: [])
    inference.serve_inference_only(model)
    for _ in range(2):
        with compose(model):
            pass
    assert entered == [("kept", ()), ("swaps", ()), ("exit swaps", ()), ("swaps", ()), ("exit swaps", ())]


def test_an_inference_only_model_reuses_a_handled_refusal_only_for_callers_handling_it(monkeypatch):
    from unsloth_zoo.mlx import inference

    entered, refused = [], []
    compose = _recording_scopes(monkeypatch, entered, ("first", {}), ("refuses", {"scope": {"fails": True}}))
    model = types.SimpleNamespace(training = False, eval = lambda: None, named_modules = lambda: [])
    inference.serve_inference_only(model)
    handle = lambda name, error: refused.append(name)
    for _ in range(2):
        with compose(model, on_error = handle):
            pass
    assert entered == [("first", ())] and refused == ["refuses"]
    with compose(model, on_error = lambda name, error: refused.append("other " + name)):
        pass
    assert refused[1:] == ["other refuses"] and entered[1:] == [("exit first", ()), ("first", ())]
    with pytest.raises(RuntimeError, match = "refuses"), compose(model):
        pass  # pragma: no cover
    assert entered[3:] == [("exit first", ()), ("first", ()), ("exit first", ())]

@pytest.mark.parametrize("change", ["invalidate", "repack_target", "release_ane_prefill", "pin_fast_verify",
                                    "failed generation", "switch", "repack epoch"])
def test_an_inference_only_model_enters_afresh_after_each_change(monkeypatch, change):
    from unsloth_zoo.mlx import repack

    entered = []
    inference, compose, model = _inference_only(monkeypatch, entered)
    if change == "invalidate":
        inference.invalidate_inference_scopes(model)
    elif change == "release_ane_prefill":
        from unsloth_zoo.mlx import ane

        ane.release_ane_prefill(model)
    elif change == "repack epoch":
        monkeypatch.setattr(repack, "_live_epoch", [repack._live_epoch[0] + 1])
    elif change == "repack_target":
        monkeypatch.setattr(repack, "_target_repackable", lambda model: True)
        monkeypatch.setattr(inference, "_release_kept_moe_plans", lambda model: None)
        monkeypatch.setattr(inference, "_lane_coverage", lambda model, modules: (None, None, [], []))
        repack.repack_target(model)
    elif change == "pin_fast_verify":
        inference.pin_fast_verify(model, True)
    elif change == "failed generation":
        with pytest.raises(KeyError), compose(model, "speculative"):
            raise KeyError
    else:
        monkeypatch.setenv("UNSLOTH_MLX_TEST_SCOPE", "1")
    assert len(entered) == (3 if change in ("switch", "repack epoch") else 6)
    with compose(model, ("batch", "speculative")):
        pass
    assert [name for name, _ in entered[3:]] == ["exit int8", "exit drafted", "exit every", "every", "drafted", "int8"]


def test_an_inference_only_model_decides_fast_verify_per_generation(monkeypatch):
    entered = []
    inference, compose, model = _inference_only(monkeypatch, entered)
    assert inference._FAST_VERIFY_SCOPE not in vars(model)
    with compose(model, ("batch", "speculative"), fast_verify = True):
        assert inference._fast_verify_held(model)
    assert [name for name, _ in entered[3:]] == ["exit int8", "exit drafted", "exit every", "every", "drafted", "int8"]


def test_an_inference_only_model_sets_its_scopes_context_in_each_generation_on_any_thread(monkeypatch):
    import contextvars
    import threading

    from unsloth_zoo.mlx import inference

    checks, seen = contextvars.ContextVar("checks", default = None), []

    @contextlib.contextmanager
    def enter(model, *args, _modules):
        token = checks.set(True)
        try:
            yield model
        finally:
            checks.reset(token)
            seen.append("exit")

    monkeypatch.setattr(inference, "INFERENCE_SCOPES", [inference.InferenceScope(enter)])
    model = types.SimpleNamespace(training = False, eval = lambda: None, named_modules = lambda: [])
    inference.serve_inference_only(model)

    def generate():
        with inference.inference_scopes(model, "batch"):
            seen.append(checks.get())
        seen.append(checks.get())

    generate()
    worker = threading.Thread(target = generate)
    worker.start()
    worker.join()
    worker = threading.Thread(target = inference.release_inference_only, args = (model,))
    worker.start()
    worker.join()
    assert seen == [True, None, True, None, "exit"] and model.__dict__.get(inference._RESIDENT_SCOPES) is None
    inference.serve_inference_only(model)
    generation = inference.inference_scopes(model, "batch")
    contextvars.copy_context().run(generation.__enter__)
    with pytest.raises(ValueError):
        contextvars.copy_context().run(generation.__exit__, None, None, None)
    inference.release_inference_only(model)
    assert seen[-1] == "exit" and len(seen) == 6


def test_warm_inference_warms_an_inference_only_model_as_one_that_is_not(monkeypatch):
    entered = []
    inference, compose, model = _inference_only(monkeypatch, entered)
    resident = model.__dict__[inference._RESIDENT_SCOPES]

    def unserved(*args, **kwargs):
        assert inference._RESIDENT_SCOPES not in model.__dict__
        with compose(model, "batch"):
            pass

    monkeypatch.setattr(inference, "_warm_inference", unserved)
    inference.warm_inference(model)
    assert [name for name, _ in entered[3:]] == ["exit int8", "exit drafted", "exit every", "every", "int8",
                                                 "exit int8", "exit every"]
    assert model.__dict__[inference._RESIDENT_SCOPES] is resident


def test_an_inference_only_model_is_sized_for_the_wired_limit_once_per_change(monkeypatch):
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():
        pytest.skip("needs real mlx.nn.Module and mlx-vlm")
    import mlx.nn as nn
    import mlx.utils

    common = pytest.importorskip("mlx_vlm.generate.common")
    from unsloth_zoo.mlx import inference

    model = nn.Linear(4, 4)
    assert inference._sized_wired_limit(common.wired_limit, model, None) is None
    inference.serve_inference_only(model)
    sized = []
    monkeypatch.setattr(mlx.utils, "tree_reduce", lambda *args: sized.append(1) or 64)
    for change in (None, None, inference.invalidate_inference_scopes):
        if change is not None:
            change(model)
        with inference._sized_wired_limit(common.wired_limit, model, None):
            pass
    assert len(sized) == 2


def test_generation_mode_leaves_an_inference_only_model_in_eval_mode_unwalked(monkeypatch):
    from unsloth_zoo.mlx import generate as generate_module

    entered = []
    inference, compose, model = _inference_only(monkeypatch, entered)
    walks, modes = [], []
    model.named_modules = lambda: walks.append(1) or [("", model)]
    model.eval = lambda: modes.append("eval") or setattr(model, "training", False)
    model.train = lambda mode = True: modes.append(("train", mode)) or setattr(model, "training", mode)
    model.training = True
    with generate_module.generation_mode(model, call = ("batch", "speculative")):
        assert model.training is False
    assert model.training is True
    model.training = False
    with generate_module.generation_mode(model, call = ("batch", "speculative")):
        pass
    assert len(walks) == 1 and len(entered) == 3 and modes.count("eval") == 1
    inference.invalidate_inference_scopes(model)
    assert vars(model)[inference._RESIDENT_SCOPES].modules is None
    for _ in range(2):
        with generate_module.generation_mode(model, call = ("batch", "speculative")):
            pass
    assert modes.count("eval") == 2
    inference.invalidate_inference_scopes(model)
    with compose(model, ("batch", "speculative")):
        pass
    assert modes.count("eval") == 3


def test_an_inference_only_model_leaves_its_idle_scopes_before_a_generation_inside_another(monkeypatch):
    entered = []
    inference, compose, model = _inference_only(monkeypatch, entered)
    other = types.SimpleNamespace(training = False, named_modules = lambda: [])
    with compose(other, ()), compose(model, "batch"):
        pass
    with compose(model, ("batch", "speculative")):
        pass
    assert [name for name, _ in entered[3:]] == [
        "every", "int8", "exit int8", "exit drafted", "exit every", "every", "int8", "exit int8", "exit every",
        "exit int8", "exit every", "every", "drafted", "int8"]


@pytest.mark.parametrize("outer", ["another model's generation", "a guard held directly"])
def test_kept_scopes_hold_what_they_set_when_first_entered_inside_another_scope(monkeypatch, outer):
    from unsloth_zoo.mlx import inference

    checks, caller, seen = contextvars.ContextVar("checks", default = None), contextvars.ContextVar("caller", default = None), []

    # As Int8's checks do, sets its guard only where no outer generation did.
    @contextlib.contextmanager
    def guard(model, *args, _modules):
        token = checks.set(True) if checks.get() is None else None
        try:
            yield model
        finally:
            if token is not None:
                checks.reset(token)

    monkeypatch.setattr(inference, "INFERENCE_SCOPES", [inference.InferenceScope(guard)])
    marked, other = (types.SimpleNamespace(training = False, eval = lambda: None, named_modules = lambda: []) for _ in range(2))
    inference.serve_inference_only(marked)
    token = caller.set("outer")
    with guard(other, _modules = ()) if outer == "a guard held directly" else inference.inference_scopes(other):
        with inference.inference_scopes(marked):
            seen.append((checks.get(), caller.get()))
    caller.reset(token)
    for _ in range(2):
        with inference.inference_scopes(marked):
            seen.append((checks.get(), caller.get()))
    assert seen == [(True, "outer"), (True, None), (True, None)]
    inference.release_inference_only(marked)


def test_warm_inference_warms_an_inference_only_model_with_its_prefill_defaults(monkeypatch):
    from unsloth_zoo.mlx import inference

    warmed = []
    monkeypatch.setattr(inference, "_warm_inference", lambda model, int8, ane, *rest: warmed.append((int8, ane)))
    model = types.SimpleNamespace(training = False, eval = lambda: None, named_modules = lambda: [])
    inference.serve_inference_only(model, int8_prefill = True, ane_prefill = False)
    inference.warm_inference(model)
    inference.warm_inference(model, ane_prefill = True)
    assert warmed == [(True, False), (True, True)]


def test_an_inference_only_model_bounds_tap_requests_by_each_generation(monkeypatch):
    from unsloth_zoo.mlx import inference

    def request(outer = None):
        return types.SimpleNamespace(outer = outer, released = False, recording = {}, recorded = [])

    monkeypatch.setattr(inference, "INFERENCE_SCOPES", [inference.InferenceScope(
        lambda model, *args, _modules: inference._exact_forwards(model, (), _modules))])
    model = types.SimpleNamespace(training = False, eval = lambda: None, named_modules = lambda: [])
    inference.serve_inference_only(model)
    inference._VERIFY_STATE.tap_request = None
    for _ in range(2):
        with inference.inference_scopes(model, "batch"):
            left = inference._VERIFY_STATE.tap_request = request()
        assert left.released and inference._VERIFY_STATE.tap_request is None
    live = inference._VERIFY_STATE.tap_request = request()
    inference.invalidate_inference_scopes(model)
    assert not live.released and inference._VERIFY_STATE.tap_request is live
    inference._VERIFY_STATE.tap_request = None


@pytest.mark.parametrize("int8_prefill,ane_prefill", [(None, None), (True, False)])
def test_warm_inference_generates_greedily_under_the_prefill_decisions(monkeypatch, int8_prefill, ane_prefill):
    import gc
    from unsloth_zoo.mlx.inference import warm_inference

    calls, events = [], []
    monkeypatch.setattr(gc, "collect", lambda *args, **kwargs: events.append("gc") or 0)
    warm_inference(types.SimpleNamespace(generate = lambda prompt, **kwargs: (calls.append((prompt.tolist(), kwargs)), events.append("gen"))),
                   int8_prefill = int8_prefill, ane_prefill = ane_prefill)
    assert calls == [([list(range(1, 65))], {"max_tokens": 2, "do_sample": False, "int8_prefill": int8_prefill,
                                              "ane_prefill": ane_prefill, "fast_verify": None})]
    assert events == ["gen", "gc"]


def test_cache_layout_tells_quantized_packings_apart():
    from types import SimpleNamespace

    from unsloth_zoo.mlx.generate import _cache_layout

    def cache(bits, group_size):
        return [SimpleNamespace(offset = 0, bits = bits, group_size = group_size)]

    assert _cache_layout(cache(8, 64)) == _cache_layout(cache(8, 64))
    assert _cache_layout(cache(8, 64)) != _cache_layout(cache(4, 64))
    assert _cache_layout(cache(8, 64)) != _cache_layout(cache(8, 32))


def test_row_quantizer_starts_uniform_rows_at_the_first_token():
    from unsloth_zoo.mlx.generate import _row_quantizer

    class BatchGenerator:
        def __init__(self, model, kv_bits=None, kv_group_size=64, kv_quant_scheme="uniform", quantized_kv_start=5000):
            pass

    module = types.SimpleNamespace(
        BatchGenerator=BatchGenerator,
        maybe_quantize_kv_cache=lambda *a, **k: None,
        turboquant_enabled=lambda bits, scheme=None: scheme == "turboquant" or float(bits) != int(bits),
    )
    assert _row_quantizer(module, {}) is None
    uniform = _row_quantizer(module, {"kv_bits": 4})
    assert uniform.keywords == {"kv_group_size": 64, "quantized_kv_start": 0, "kv_bits": 4}
    turbo = _row_quantizer(module, {"kv_bits": 3.5, "kv_quant_scheme": "turboquant"})
    assert turbo.keywords["quantized_kv_start"] == 5000


_SINGLE_ROW_MODEL = '''
def _is_single_row_batch_cache(entry):
    return entry.rows == 1


def _extract_row_cache(entry, row):
    return entry


class Model(dict):
    fa_idx = 0

    def __call__(self, inputs, inputs_embeds=None, mask=None, cache=None, position_ids=None,
                 capture_layer_ids=None, hidden_sink=None):
        taken = hidden_sink is None and _is_single_row_batch_cache(cache[self.fa_idx])
        if taken:
            cache[self.fa_idx] = _extract_row_cache(cache[self.fa_idx], 0)
        self.seen.append(taken)
        return taken
'''


def test_single_row_decode_skips_the_shortcut_only_for_an_unpadded_decode_step():
    import mlx.core as mx

    from unsloth_zoo.mlx.generate import single_row_batch_decode

    namespace = {}
    exec(_SINGLE_ROW_MODEL, namespace)
    Model, native = namespace["Model"], namespace["_is_single_row_batch_cache"]
    inner = Model()
    inner.seen = []
    model = types.SimpleNamespace(named_modules = lambda: [("stub", types.SimpleNamespace()), ("model", inner)])
    row = lambda pad, rows = 1: types.SimpleNamespace(rows = rows, left_padding = mx.array([pad] * rows))
    step, prefill = mx.zeros((1, 1)), mx.zeros((1, 4))
    with single_row_batch_decode(model):
        with single_row_batch_decode(model):
            patched = type(inner)
        assert type(inner) is patched and patched is not Model
        # A call filling a hidden sink never takes the shortcut, so it is never run twice to compare.
        inner(step, cache = [row(0)], hidden_sink = [])
        # The first-use comparison runs on Metal; here the class is taken as already verified.
        patched._unsloth_single_row_verdict = True
        for cache, inputs in ((row(0), step), (row(2), step), (row(0), prefill), (row(0, rows = 2), mx.zeros((2, 1)))):
            inner(inputs, cache = [cache])
        assert inner.seen == [False, False, True, True, False]
        patched._unsloth_single_row_verdict = False
        inner(step, cache = [row(0)])
        assert inner.seen[-1] is True
    assert type(inner) is Model and "_unsloth_single_row_scopes" not in vars(inner)
    # The stand-in predicate answers as mlx-vlm's own outside a skipped call.
    assert namespace["_is_single_row_batch_cache"]._unsloth_native is native
    assert namespace["_is_single_row_batch_cache"](row(0)) is True


def test_target_head_runs_more_rows_than_one_lane_launch_in_fp32_launches(monkeypatch):
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():
        pytest.skip("needs real mlx.nn.QuantizedLinear")
    import mlx.core as mx
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul

    head = nn.QuantizedLinear(64, 16, bias = False, group_size = 64, bits = 4)
    head.eval().set_dtype(mx.bfloat16)
    head._unsloth_lane_qmm = True
    launches = []

    def lane_qmm(x, w, scales, biases, group_size, bits, output_dtype = None):
        launches.append(x.shape[0])
        return mx.zeros((x.shape[0], w.shape[0]), dtype = output_dtype)

    monkeypatch.setattr(matmul, "lane_qmm", lane_qmm)
    monkeypatch.setattr(inference, "_bindings_intact", lambda bindings: True)
    w, scales, biases = head["weight"], head["scales"], head["biases"]
    signature = (mx.bfloat16, w.dtype, w.shape, scales.dtype, scales.shape, biases.dtype, biases.shape, 64, 4, head.mode)
    # A dict attribute on an mlx Module lands in its state, not __dict__, where the head reads admissions.
    key = lambda rows: inference._lane_ready_shape((1, rows, 64))
    head.__dict__["_unsloth_lane_qmm_ready"] = {key(rows): (None, signature) for rows in (32, 8)}
    fp32 = inference._TargetHeadFP32(head, ())
    x = mx.ones((2, 20, 64), dtype = mx.bfloat16)
    y = fp32(x)
    assert launches == [32, 8] and y.dtype == mx.float32 and y.shape == (2, 20, 16)
    # A launch shape not yet admitted keeps the whole call on the stock head, never mixed precisions.
    del head.__dict__["_unsloth_lane_qmm_ready"][key(8)]
    launches.clear()
    assert fp32(x).dtype == mx.bfloat16 and launches == [32]
    head.__dict__["_unsloth_lane_qmm_ready"][key(4)], head._unsloth_lane_verify_scopes = (None, signature), 1
    for low in (3, 4):
        monkeypatch.setattr(inference, "_LANE_LOW_ROWS", low)
        launches.clear()
        assert (fp32(x[:1, :4]).dtype, launches) == ((mx.float32, [4]) if low < 4 else (mx.bfloat16, []))


def test_stop_string_trims_device_logprobs_with_the_tokens():
    tokenizer = _CharTokenizer()
    pending = _PendingResult(_new_detokenizer(tokenizer), _StopStringScanner(("<STOP>",)))
    for token, value in ((1, "a"), (2, "b"), (3, "c")):
        pending.append(tokenizer, token, -0.1, value)
    assert pending.token_ids == [1] and pending.logprob_values == ["a"]


@pytest.mark.parametrize("layout", ["adjacent", "nonadjacent"])
def test_shared_prefixes_live_only_while_their_rows_can_decode(monkeypatch, layout):
    import weakref
    from unsloth_zoo.mlx import generate as engine

    class Prefix:
        def __init__(self, ids):
            self.ids = ids

    alive, peak, added = weakref.WeakSet(), [0], []

    class Session:
        prefix_counts = engine._TextBatchSession.prefix_counts

        def __init__(self, adapter):
            self.adapter, self.rows = adapter, []

        rows_in_flight = property(lambda self: len(self.rows))

        def prefill_prompt(self, ids, progress=None):
            prefix = Prefix(ids)
            alive.add(prefix)
            peak[0] = max(peak[0], len(alive))
            return prefix

        def add(self, request, prefix=None, progress=None):
            added.append((tuple(request.prompt_token_ids), prefix and prefix.ids))
            self.rows.append(prefix)

        def step(self):
            self.rows.pop(0)
            return iter(())

        def close(self):
            pass

    monkeypatch.setattr(engine, "_TextBatchSession", Session)
    adapter = _TextBatchAdapter.__new__(_TextBatchAdapter)
    adapter.model, adapter.tokenizer = types.SimpleNamespace(), _CharTokenizer()
    adapter.defaults = GenerationDefaults(share_prompt_prefill=True, completion_batch_size=4, prefill_batch_size=1)
    prompts = [(p, p + 1) for p in range(10, 26)]
    order = [ids for ids in prompts for _ in range(2)] if layout == "adjacent" else prompts * 2
    list(adapter.stream([GenerationRequest(prompt_token_ids=ids) for ids in order]))
    assert added == [(ids, ids) for ids in order] and peak[0] <= 2 * 4


@pytest.mark.parametrize("installed, served", [("0.31.3", False), ("0.32.0", True), ("0.32.2", True)])
def test_batched_draws_decline_an_mlx_lm_that_samples_each_row_alone(monkeypatch, installed, served):
    import importlib.metadata
    from unsloth_zoo.mlx import generate as engine

    monkeypatch.setattr(importlib.metadata, "version", lambda name: installed if name == "mlx-lm" else "0")
    monkeypatch.setattr(engine, "_batched_draws_match", lambda: True)
    engine._mlx_lm_batches_one_sampler.cache_clear()
    generator = types.SimpleNamespace(_generation_batch=types.SimpleNamespace(uids=[]),
                                      _prompt_batch=types.SimpleNamespace(split=lambda indices: None))
    try:
        assert engine._BatchedDraws.serves(generator) is served
    finally:
        engine._mlx_lm_batches_one_sampler.cache_clear()


@pytest.mark.skipif(importlib.import_module("mlx_simulation").mlx_is_simulated(), reason="needs real mlx.random")
@pytest.mark.parametrize("rows_reduce_alike", [True, False])
def test_batched_draws_match_per_row_samplers_on_either_reduction_route(monkeypatch, rows_reduce_alike):
    import mlx.core as mx
    from unsloth_zoo.mlx import generate as engine

    monkeypatch.setattr(engine, "_row_reductions_match", lambda rows, n: rows_reduce_alike)
    logprobs = mx.random.normal((3, 4096), key=mx.random.key(1)) * 3
    params = [SamplingParams(temperature=0.9, seed=seed) for seed in (2, 5, 9)]
    alone = [engine._seeded_sampler(None, row) for row in params]
    keys = mx.stack([mx.random.key(row.seed) for row in params])
    for _ in range(20):
        keys, drawn = engine._draw_rows(keys, logprobs, 0.9)
        assert drawn.tolist() == [alone[row](logprobs[row:row + 1]).item() for row in range(3)]


def test_overlapped_prefill_leaves_an_mlx_vlm_without_ar_generate_step_alone(monkeypatch):
    # A generate.ar without generate_step (the Linux mlx simulation's stub) must leave dispatch alone, not raise on load.
    from unsloth_zoo.mlx import generate as zoo_generate

    own_step = object()
    dispatch = types.ModuleType("mlx_vlm.generate.dispatch")
    dispatch.generate_step = own_step
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate.ar", types.ModuleType("mlx_vlm.generate.ar"))
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate.dispatch", dispatch)
    zoo_generate.install_overlapped_prefill()
    assert dispatch.generate_step is own_step


def test_a_discarded_int8_hold_forgets_qsa_verdicts_recorded_since(monkeypatch):
    inference = pytest.importorskip("unsloth_zoo.mlx.inference")
    from unsloth_zoo.mlx import generate

    monkeypatch.setattr(inference, "_QSA_VERDICTS", {(8, 64, 16, False): True})
    monkeypatch.setattr(inference, "_QSA_FUSED_VERDICTS", {(8, 64, 16, "bf16"): True})
    monkeypatch.setattr(generate, "_roll_back_int8", lambda *_: None)
    kept = generate._qsa_verdict_keys()
    inference._QSA_VERDICTS[(4, 128, 32, False)] = True
    inference._QSA_FUSED_VERDICTS[(8, 64, 16, "fp16")] = False
    batch = types.SimpleNamespace(prompt_cache = [], _unsloth_prefilled = 5)
    generate._discard_int8_hold(batch, ("checks", [], [], {"_unsloth_prefilled": 3}, kept))
    assert inference._QSA_VERDICTS == {(8, 64, 16, False): True}
    assert inference._QSA_FUSED_VERDICTS == {(8, 64, 16, "bf16"): True}
    assert batch._unsloth_prefilled == 3 and batch._unsloth_discards == 1
