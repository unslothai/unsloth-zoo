# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib
from types import SimpleNamespace

import io
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

# Other tests' mlx stub defeats importorskip.
if "mlx_simulation" in (getattr(mx, "__file__", "") or ""):
    pytest.skip("mlx.core is the tests/mlx_simulation stub, not real MLX",
                allow_module_level = True)

from mlx.utils import tree_flatten, tree_map                       # noqa: E402

from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig  # noqa: E402
from unsloth_zoo.mlx.utils import (                                # noqa: E402
    FiniteTextBatchPlan, _FiniteTextRow, _mlx_rng_key,
    _reported_unrewindable_keys,
    _preserved_preprocessing_rng, _restore_mlx_rng_key,
)

# High word's top bit set, so a rewind that packs the seed as signed is visible.
_SPLIT_KEY_SEED = 0xFEDCBA9876543210


class _NoItemAssignment:

    def __init__(self, words = None, dtype = None):
        self._words = words
        # mlx stores uint32; a wider dtype lets an out-of-range word reach capture.
        self._dtype = dtype

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index not in (0, -1):
            raise IndexError("random state index out of range")
        if self._words is None:
            return mx.random.key(_SPLIT_KEY_SEED)
        return mx.array(list(self._words), dtype = self._dtype or mx.uint32)

    def __iter__(self):
        return iter([self[0]])


@pytest.fixture(autouse = True)
def _forget_reported_key_problems():
    """The report-once set is process-global and would silence later tests' warnings."""
    _reported_unrewindable_keys.clear()
    yield
    _reported_unrewindable_keys.clear()


@contextlib.contextmanager
def _shadowing_random_state(replacement):
    """mlx serves state via __getattr__; a set-back attribute would hide the hook."""
    sentinel = object()
    original = mx.random.__dict__.get("state", sentinel)
    setattr(mx.random, "state", replacement)
    try:
        yield
    finally:
        if original is sentinel:
            delattr(mx.random, "state")
        else:
            setattr(mx.random, "state", original)


def _draw():
    value = mx.random.uniform(shape = (8,))
    mx.eval(value)
    return value.tolist()


def _draw_after_seed(seed):
    mx.random.seed(seed)
    return _draw()


@pytest.mark.parametrize("seed", [
    0, 1, 2**31 - 1, 2**31, 2**32 - 1, 2**32, 2**63 - 1, 2**63, 2**64 - 1,
    _SPLIT_KEY_SEED,
])
def test_the_key_packing_is_exactly_invertible(seed):
    words = mx.random.key(seed).tolist()
    assert words == [seed >> 32, seed & 0xFFFFFFFF]
    assert ((int(words[0]) << 32) | int(words[1])) == seed

    mx.random.seed(seed)
    assert _mlx_rng_key() == (seed >> 32, seed & 0xFFFFFFFF)


def test_restore_reproduces_the_draws_that_followed_the_capture():
    mx.random.seed(17)
    _draw()

    key = _mlx_rng_key()
    assert key is not None
    expected = _draw()

    _restore_mlx_rng_key(key)
    assert _draw() == expected


def test_restore_works_where_the_state_refuses_item_assignment():
    expected = _draw_after_seed(_SPLIT_KEY_SEED)

    mx.random.seed(1)
    with _shadowing_random_state(_NoItemAssignment()):
        key = _mlx_rng_key()
        assert key == tuple(mx.random.key(_SPLIT_KEY_SEED).tolist())
        _restore_mlx_rng_key(key)

    assert _draw() == expected


def test_capture_reads_nothing_where_the_state_is_not_indexable():
    with _shadowing_random_state(lambda: {"counter": 0}):
        assert _mlx_rng_key() is None

    mx.random.seed(5)
    expected = _draw()
    mx.random.seed(5)
    _restore_mlx_rng_key(None)
    assert _draw() == expected


def test_shadowing_the_state_does_not_outlive_the_test():
    before = _mlx_rng_key()
    assert before is not None

    with _shadowing_random_state(_NoItemAssignment((7, 9))):
        assert _mlx_rng_key() == (7, 9)

    assert _mlx_rng_key() == before
    mx.random.state[0]
    _draw()


@pytest.mark.parametrize("words", [(-1, -2), (-2147483648, 5), (0, -1)])
def test_restore_reinterprets_signed_words(words):
    """A negative word is the two's-complement reading of the stored uint32."""
    _restore_mlx_rng_key(words)
    assert _mlx_rng_key() == (words[0] & 0xFFFFFFFF, words[1] & 0xFFFFFFFF)


@pytest.mark.parametrize("words", [
    (2**32, 0), (0, 2**32), (2**62, 1), (-(2**31) - 1, 0), (0, -(2**40)),
])
def test_words_that_are_not_32_bit_are_declined_not_truncated(words):
    """Masking (2**32, 0) gives (0, 0), a plausible wrong key."""
    _restore_mlx_rng_key((0, 0))
    before = _mlx_rng_key()

    with _shadowing_random_state(_NoItemAssignment(words, dtype = mx.int64)):
        with pytest.warns(RuntimeWarning, match = "not a 32-bit word"):
            assert _mlx_rng_key() is None

    _reported_unrewindable_keys.clear()
    with pytest.warns(RuntimeWarning, match = "not a 32-bit word"):
        _restore_mlx_rng_key(words)
    assert _mlx_rng_key() == before


@pytest.mark.parametrize("state,expect_words", [
    ((2**32, 0), False),
    ((1, 2, 3), False),
])
def test_warnings_as_errors_does_not_turn_declining_into_raising(state, expect_words):
    dtype = mx.int64 if len(state) == 2 else mx.uint32
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with _shadowing_random_state(_NoItemAssignment(state, dtype = dtype)):
            assert _mlx_rng_key() is None
        _restore_mlx_rng_key(state[:2])
    assert expect_words is False


def test_capture_reinterprets_a_state_whose_words_are_not_unsigned():
    with _shadowing_random_state(_NoItemAssignment((0xFFFFFFFF, 0xFFFFFFFE))):
        words = _mlx_rng_key()
    assert words == (0xFFFFFFFF, 0xFFFFFFFE)
    _restore_mlx_rng_key(words)
    assert _mlx_rng_key() == words


@pytest.mark.parametrize("n", [1, 3, 4])
def test_a_key_that_is_not_two_words_is_reported_rather_than_swallowed(n):
    class _WideKey:
        def __len__(self): return 1
        def __getitem__(self, index): return mx.array([1] * n, dtype = mx.uint32)

    with _shadowing_random_state(_WideKey()):
        with pytest.warns(RuntimeWarning, match = "random key"):
            assert _mlx_rng_key() is None


def test_an_unreadable_state_does_not_warn():
    import warnings
    with _shadowing_random_state(lambda: {"counter": 0}):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert _mlx_rng_key() is None


def test_preserved_preprocessing_rng_rewinds_the_mlx_key():
    mx.random.seed(99)
    expected = _draw()

    mx.random.seed(99)
    with _preserved_preprocessing_rng():
        _draw()
    assert _draw() == expected


def test_preserved_preprocessing_rng_rewinds_even_when_the_block_raises():
    mx.random.seed(64)
    expected = _draw()

    mx.random.seed(64)
    with pytest.raises(ValueError):
        with _preserved_preprocessing_rng():
            _draw()
            raise ValueError("preprocessing blew up")
    assert _draw() == expected


def test_preserved_preprocessing_rng_does_not_mask_the_block_s_exception():
    with pytest.raises(ValueError, match = "the real problem"):
        with _preserved_preprocessing_rng():
            raise ValueError("the real problem")


def test_preserved_preprocessing_rng_is_inert_when_the_state_is_unreadable():
    with _shadowing_random_state(lambda: {"counter": 0}):
        with _preserved_preprocessing_rng():
            pass
        with pytest.raises(KeyError, match = "inner"):
            with _preserved_preprocessing_rng():
                raise KeyError("inner")


class _TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(128, 4)
        self.proj = nn.Linear(4, 128, bias = False)
        self._config = {"model_type": "tiny"}

    def __call__(self, input_ids):
        return self.proj(self.embed(input_ids))

    def train(self, mode = True):
        return self

    @property
    def state(self):
        return []


def test_a_runtime_compile_failure_retries_eagerly_from_the_captured_key(tmp_path, monkeypatch):
    keys = []
    failed = False

    def compile_spy(fn, **_kwargs):
        def compiled(*args):
            nonlocal failed
            if not failed:
                failed = True
                keys.append(_mlx_rng_key())
                _draw()
                raise RuntimeError("compile runtime failure")
            return fn(*args)
        return compiled

    def value_and_grad_recording_key(model, fn):
        def wrapped(*args):
            keys.append(_mlx_rng_key())
            return fn(*args), tree_map(mx.zeros_like, model.trainable_parameters())
        return wrapped

    monkeypatch.setattr(mx, "compile", compile_spy)
    monkeypatch.setattr(nn, "value_and_grad", value_and_grad_recording_key)

    rows = tuple(
        _FiniteTextRow(tuple(range(1, width + 1)), offset = 1, labels = None)
        for width in (10, 11)
    )
    trainer = MLXTrainer(
        _TinyLM(),
        SimpleNamespace(pad_token_id = 99, eos_token_id = 2),
        [],
        args = MLXTrainingConfig(
            max_steps = 2,
            gradient_accumulation_steps = 1,
            compile = True,
            use_cce = False,
            gradient_checkpointing = False,
            cast_norm_output_to_input_dtype = False,
            max_grad_norm = 0.0,
            max_grad_leaf_norm = 0.0,
            disable_memory_limits = True,
            logging_steps = 2,
            output_dir = str(tmp_path),
        ),
    )
    trainer._batches = FiniteTextBatchPlan(
        rows,
        tuple((index,) for index in range(len(rows))),
        max_seq_length = 64,
        pad_id = 99,
    )
    trainer._build_optimizer = lambda _total_steps: SimpleNamespace(
        learning_rate = mx.array(1e-5),
        state = {},
        update = lambda _model, _grad: None,
    )
    trainer.save_model = lambda *_args, **_kwargs: None

    result = trainer.train()

    assert result["compile_scope"] == "fallback_eager"
    assert len(keys) >= 2, keys
    assert keys[1] == keys[0]


class _HostSyncLM(_TinyLM):

    state = nn.Module.state

    def __call__(self, input_ids):
        hidden = self.embed(input_ids)
        if hidden.sum().item() > float("inf"):
            hidden = -hidden
        return self.proj(hidden)


def test_a_runtime_compile_failure_trains_eagerly_on_the_pre_trace_state(tmp_path):
    model = _HostSyncLM()
    before = {k: mx.array(v) for k, v in tree_flatten(model.parameters())}
    trainer = MLXTrainer(
        model,
        SimpleNamespace(pad_token_id = 99, eos_token_id = 2),
        [],
        args = MLXTrainingConfig(
            max_steps = 2,
            gradient_accumulation_steps = 1,
            learning_rate = 1e-2,
            compile = True,
            use_cce = False,
            gradient_checkpointing = False,
            cast_norm_output_to_input_dtype = False,
            max_grad_norm = 0.0,
            max_grad_leaf_norm = 0.0,
            disable_memory_limits = True,
            logging_steps = 2,
            output_dir = str(tmp_path),
        ),
    )
    trainer._batches = FiniteTextBatchPlan(
        tuple(_FiniteTextRow(tuple(range(1, 11)), offset = 1, labels = None) for _ in range(2)),
        ((0,), (1,)),
        max_seq_length = 64,
        pad_id = 99,
    )
    trainer.save_model = lambda *_args, **_kwargs: None

    result = trainer.train()

    assert result["compile_scope"] == "fallback_eager"
    after = dict(tree_flatten(model.parameters()))
    mx.eval(list(after.values()))
    assert not mx.array_equal(after["proj.weight"], before["proj.weight"])


def test_every_compile_fallback_rewinds_the_rng_before_retrying_eagerly():
    """No unit test can raise the DDP retry's group, so restores are pinned on the AST."""
    import ast
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(MLXTrainer._train_inner))
    tree = ast.parse(source)

    def calls_named(name, root = tree):
        return [
            node for node in ast.walk(root)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == name
        ]

    restores = []
    for capture, restore in (("_mlx_rng_key", "_restore_mlx_rng_key"),
                             ("_compile_state_snapshot", "_restore_compile_state")):
        assert len(calls_named(capture)) == 2, (
            f"expected both compile fallbacks to call {capture}"
        )
        assert len(calls_named(restore)) == 2, (
            f"expected both compile fallbacks to call {restore}"
        )
        restores += calls_named(restore)

    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def ancestors(node):
        while node in parents:
            node = parents[node]
            yield node

    # DDP restores in an if after the try, since it syncs ranks first.
    for restore in restores:
        recovery = [a for a in ancestors(restore)
                    if isinstance(a, (ast.ExceptHandler, ast.If))]
        assert recovery, "a restore sits on the happy path, not a recovery branch"
        branch = recovery[0]
        retries = calls_named("step_fn", branch)
        assert retries, "a recovery branch rewinds but never retries"
        for retry in retries:
            assert restore.lineno < retry.lineno, (
                "an eager fallback re-runs the step before rewinding"
            )


def test_an_unsupported_key_is_reported_once_not_once_per_step():
    """The word in the message defeats the warnings registry."""
    seen = []
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        for word in range(2**32, 2**32 + 25):
            with _shadowing_random_state(
                _NoItemAssignment((word, 0), dtype = mx.int64)
            ):
                assert _mlx_rng_key() is None
            seen.append(word)
    assert len(seen) == 25
    runtime = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(runtime) == 1, [str(w.message) for w in runtime]

    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        for _ in range(5):
            with _shadowing_random_state(_NoItemAssignment((1, 2, 3))):
                assert _mlx_rng_key() is None
    runtime = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(runtime) == 1, [str(w.message) for w in runtime]


@pytest.mark.parametrize("stderr_factory,label", [
    (lambda: _closed_stream(), "closed stderr"),
    (lambda: _hostile_stream(), "stderr.write raises"),
])
def test_an_unreportable_diagnostic_still_does_not_raise(stderr_factory, label):
    _reported_unrewindable_keys.clear()
    original = sys.stderr
    sys.stderr = stderr_factory()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with _shadowing_random_state(
                _NoItemAssignment((2**32, 0), dtype = mx.int64)
            ):
                assert _mlx_rng_key() is None
    finally:
        sys.stderr = original


def _closed_stream():
    stream = io.StringIO()
    stream.close()
    return stream


def _hostile_stream():
    class _Hostile(io.TextIOBase):
        def write(self, _s):
            raise OSError("stream is gone")

    return _Hostile()


class _DropoutLM(_TinyLM):

    state = nn.Module.state
    train = nn.Module.train

    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.5)

    def __call__(self, input_ids):
        return self.proj(self.dropout(self.embed(input_ids)))


@pytest.mark.parametrize("compile", [False, True])
@pytest.mark.parametrize("saves_key", [True, False])
def test_a_resumed_run_continues_the_dropout_masks(tmp_path, compile, saves_key):
    def run(output, resume = None):
        mx.random.seed(5)
        trainer = MLXTrainer(
            _DropoutLM(),
            SimpleNamespace(pad_token_id = 99, eos_token_id = 2),
            [],
            args = MLXTrainingConfig(
                max_steps = 4,
                save_steps = 2,
                gradient_accumulation_steps = 1,
                learning_rate = 1e-2,
                compile = compile,
                use_cce = False,
                gradient_checkpointing = False,
                cast_norm_output_to_input_dtype = False,
                disable_memory_limits = True,
                logging_steps = 1,
                output_dir = str(tmp_path / output),
            ),
        )
        trainer._batches = FiniteTextBatchPlan(
            tuple(_FiniteTextRow(tuple(range(1, 11)), offset = 1, labels = None) for _ in range(4)),
            ((0,), (1,), (2,), (3,)),
            max_seq_length = 64,
            pad_id = 99,
        )
        trainer.save_model = lambda *_args, **_kwargs: None
        result = trainer.train(resume_from_checkpoint = resume)
        assert result["compile_scope"] != "fallback_eager"
        return trainer._train_loss_history

    whole = run("whole")
    checkpoint = tmp_path / "whole" / "checkpoint-2"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if not saves_key:
        # A checkpoint from before the key was saved still resumes.
        state.pop("mlx_rng_keys", None)
        (checkpoint / "trainer_state.json").write_text(json.dumps(state))
    resumed = run("resumed", str(checkpoint))
    assert len(resumed) == len(whole) == 4
    assert (resumed == pytest.approx(whole, abs = 1e-6)) is saves_key


@pytest.mark.parametrize("keys,expected", [
    ([[3, 4], [5, 6]], (5, 6)), ([[3, 4]], (3, 4)), ([[3, 4], [-1, -1]], (0, 9)), ([], (0, 9)), (None, (0, 9)),
])
def test_each_rank_takes_back_its_own_key(keys, expected):
    mx.random.seed(9)
    MLXTrainer._restore_rng_key(SimpleNamespace(distributed_rank = 1), keys)
    assert _mlx_rng_key() == expected


def test_each_rank_resumes_with_its_own_dropout_masks(tmp_path):
    launcher = Path(sys.executable).with_name("mlx.launch")
    if not launcher.exists():
        pytest.skip("mlx.launch not found beside current Python executable")

    script = tmp_path / "ddp_resume_probe.py"
    script.write_text("""import json, sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

class Tokenizer:
    pad_token_id = eos_token_id = 2
    def encode(self, text): return [int(part) for part in str(text).split()]
    def __call__(self, text, **_kwargs): return {"input_ids": self.encode(text)}

class LM(nn.Module):
    def __init__(self):
        super().__init__(); self.embed = nn.Embedding(64, 8); self.dropout = nn.Dropout(0.5)
        self.proj = nn.Linear(8, 64, bias=False); self._config = {"model_type": "tiny"}
    def __call__(self, x): return self.proj(self.dropout(self.embed(x)))

rank, out = int(mx.distributed.init().rank()), Path(sys.argv[1])

def run(name, resume=None):
    mx.random.seed(123)
    model = LM()
    mx.random.seed(500 + rank)
    trainer = MLXTrainer(model, Tokenizer(), [{"text": f"{i} {i + 1} {i + 2}"} for i in range(10, 18)], args=MLXTrainingConfig(per_device_train_batch_size=1, gradient_accumulation_steps=1, max_steps=4, logging_steps=1, save_steps=2, learning_rate=1e-2, max_seq_length=8, output_dir=str(out / name), use_cce=False, gradient_checkpointing=False, cast_norm_output_to_input_dtype=False, dataset_order="sequential"))
    trainer.save_model = lambda *_args, **_kwargs: None
    trainer.train(resume_from_checkpoint=resume)
    return trainer.model.embed.weight, trainer._distributed_world_size

whole, world = run("whole")
resumed, _ = run("resumed", str(out / "whole" / "checkpoint-2"))
(out / f"rank{rank}.json").write_text(json.dumps({"world": world, "delta": mx.abs(whole - resumed).max().item()}))
""",
        encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc = subprocess.run(
        [str(launcher), "-n", "2", "--backend", "ring", "--cwd", str(repo_root), sys.executable, str(script), str(tmp_path)],
        capture_output=True, env=env, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ranks = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in (0, 1)]
    assert [rank["world"] for rank in ranks] == [2, 2]
    assert max(rank["delta"] for rank in ranks) < 1e-5, ranks
