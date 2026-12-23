# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tokenizing without worker processes (Windows, macOS, offload_layers, little RAM) uses the tokenizer's threads."""

import faulthandler
import multiprocessing
import os
import signal
import subprocess
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import unsloth_zoo
from unsloth_zoo import dataset_utils
from unsloth_zoo.dataset_num_proc import NUM_PROC_ENV_VAR

ENV = "TOKENIZERS_PARALLELISM"
WINDOWS = sys.platform == "win32"
WORDS = [f"word{i}" for i in range(200)]


def _tokenizer():
    vocab = {"<unk>": 0, "<eos>": 1, **{w: i + 2 for i, w in enumerate(WORDS)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object = backend, unk_token = "<unk>", eos_token = "<eos>", pad_token = "<eos>",
        chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}",
    )


class _Seen(PreTrainedTokenizerFast):
    """The value the Rust encoder reads on each batch."""
    log = []

    def _batch_encode_plus(self, *args, **kwargs):
        _Seen.log.append(os.environ.get(ENV))
        return super()._batch_encode_plus(*args, **kwargs)

    def _encode_plus(self, *args, **kwargs):
        _Seen.log.append(os.environ.get(ENV))
        return super()._encode_plus(*args, **kwargs)


@pytest.fixture
def tokenizer(monkeypatch):
    tok = _tokenizer()
    tok.__class__ = _Seen
    _Seen.log = []
    # As unsloth_zoo leaves it where the user set nothing, whatever launched pytest had.
    if WINDOWS:
        monkeypatch.delenv(ENV, raising = False)
    else:
        monkeypatch.setenv(ENV, "false")
    monkeypatch.setattr(unsloth_zoo, "_TOKENIZER_THREADS_OFF", not WINDOWS, raising = False)
    monkeypatch.setattr(unsloth_zoo, "_TOKENIZER_THREADS_PID", os.getpid(), raising = False)
    monkeypatch.setenv(NUM_PROC_ENV_VAR, "0")
    return tok


def _rows(kind, n = 64):
    text = [" ".join(WORDS[(i + j) % 200] for j in range(3 + i % 20)) for i in range(n)]
    if kind == "text":
        return Dataset.from_dict({"text": text})
    turn = lambda role, t: [{"role": role, "content": t}]
    if kind == "messages":
        return Dataset.from_dict({"messages": [turn("user", t) + turn("assistant", t) for t in text]})
    return Dataset.from_dict({"prompt": [t + " " for t in text], "completion": text})


def _prepare(tokenizer, kind):
    trainer = types.SimpleNamespace(model = None, data_collator = None)
    args = types.SimpleNamespace(max_length = 128, dataset_text_field = "text", dataset_num_proc = None,
                                 remove_unused_columns = True)
    _Seen.log = []
    out = dataset_utils.sft_prepare_dataset(trainer, _rows(kind), tokenizer, args, False, None, "train")
    return out["input_ids"]


@pytest.mark.parametrize("kind", ["text", "messages", "prompt completion"])
def test_a_map_without_workers_uses_the_tokenizer_threads(tokenizer, kind, monkeypatch):
    before = os.environ.get(ENV)
    ids = _prepare(tokenizer, kind)
    assert len(ids) == 64 and _Seen.log
    # The last call is the map's; the ones before it only look at single rows.
    assert _Seen.log[-1] is None, _Seen.log
    assert os.environ.get(ENV) == before
    monkeypatch.setenv(ENV, "false")
    monkeypatch.setattr(unsloth_zoo, "_TOKENIZER_THREADS_OFF", False, raising = False)
    assert _prepare(tokenizer, kind) == ids
    assert set(_Seen.log) == {"false"}  # the user's own choice stays


def test_threads_are_off_again_after_an_error_and_with_workers(tokenizer, monkeypatch):
    monkeypatch.setenv(ENV, "false")
    monkeypatch.setattr(unsloth_zoo, "_TOKENIZER_THREADS_OFF", True, raising = False)
    with pytest.raises(ValueError):
        with dataset_utils._tokenizer_threads(None):
            assert ENV not in os.environ
            raise ValueError
    assert os.environ[ENV] == "false"
    with dataset_utils._tokenizer_threads(2):
        assert os.environ[ENV] == "false"
    monkeypatch.delenv(ENV)
    with dataset_utils._tokenizer_threads(None):
        assert ENV not in os.environ


def test_an_earlier_map_with_workers_does_not_leave_the_threads_off(tokenizer, monkeypatch):
    # datasets restores os.environ by replacing the object, so the value it set stays in the process environment.
    import ctypes

    if WINDOWS:
        get = ctypes.windll.kernel32.GetEnvironmentVariableW
        real = lambda: get(ENV, ctypes.create_unicode_buffer(8), 8)
    else:
        get = ctypes.CDLL(None).getenv
        get.restype = ctypes.c_char_p
        real = lambda: get(ENV.encode())
    monkeypatch.delenv(ENV, raising = False)
    os.putenv(ENV, "false")
    assert real() and ENV not in os.environ
    with dataset_utils._tokenizer_threads(2):
        assert real()
    with dataset_utils._tokenizer_threads(None):
        assert not real()


def _encode(tokenizer):
    return len(tokenizer([" ".join(WORDS)] * 256)["input_ids"])


def _prepare_text(tokenizer):
    return len(_prepare(tokenizer, "text"))


def _put(queue, work, tokenizer):
    queue.put(work(tokenizer))


def _in_fork(work, tokenizer):
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(target = _put, args = (queue, work, tokenizer), daemon = True)
    child.start()
    try:
        return queue.get(timeout = 60)
    finally:
        child.kill()


@pytest.mark.skipif(WINDOWS, reason = "Windows has no fork")
@pytest.mark.parametrize("during", [False, True])
@pytest.mark.parametrize("work, rows", [(_encode, 256), (_prepare_text, 64)])
def test_a_forked_process_never_waits_for_the_parents_threads(tokenizer, work, rows, during):
    # DataLoader workers, a launcher that prepares the dataset again, or another thread forking during the map.
    if during:
        with dataset_utils._tokenizer_threads(None):
            _encode(tokenizer)
            assert _in_fork(work, tokenizer) == rows
    else:
        _prepare(tokenizer, "text")
        assert _in_fork(work, tokenizer) == rows
    assert os.environ[ENV] == "false"


def _encode_texts(tokenizer, texts):
    return tokenizer(list(texts))["input_ids"]


def _encode_columns(tokenizer, columns):
    return {"ids": _encode_texts(tokenizer, columns["text"])}


def _reward(tokenizer, text):
    return _encode_texts(tokenizer, [text] * 64)[0]


def _run_workers():
    """Run as a script: every kind of worker process tokenizes after a map that used the tokenizer's threads."""
    from torch.utils.data import DataLoader
    from unsloth_zoo.rl_environments import execute_with_time_limit

    faulthandler.dump_traceback_later(240)
    tokenizer = _tokenizer()
    _prepare(tokenizer, "text")
    assert os.environ[ENV] == "false"
    rows = _rows("text")
    texts = rows["text"][:]
    want = _encode_texts(tokenizer, texts)

    # macOS spawns DataLoader workers unless told to fork.
    for method in sorted({multiprocessing.get_start_method(), "fork"}):
        loader = DataLoader(texts, batch_size = 8, num_workers = 2, collate_fn = partial(_encode_texts, tokenizer),
                            multiprocessing_context = method)
        assert [ids for batch in loader for ids in batch] == want
        print("OK DataLoader", method, flush = True)

    mapped = rows.map(partial(_encode_columns, tokenizer), batched = True, batch_size = 8, num_proc = 2)
    assert mapped["ids"][:] == want
    print("OK map", flush = True)

    with ProcessPoolExecutor(2, mp_context = multiprocessing.get_context("fork")) as pool:
        assert list(pool.map(partial(_reward, tokenizer), texts)) == want
    assert execute_with_time_limit(60, backend = "process")(partial(_encode_texts, tokenizer))(texts) == want
    print("OK rewards", flush = True)


@pytest.mark.skipif(WINDOWS, reason = "Windows has no fork")
def test_workers_tokenize_after_the_map():
    env = {k: v for k, v in os.environ.items() if k != ENV}
    root = os.path.dirname(os.path.dirname(unsloth_zoo.__file__))
    env.update({NUM_PROC_ENV_VAR: "0", "PYTHONPATH": os.pathsep.join([root, env.get("PYTHONPATH", "")])})
    run = subprocess.Popen([sys.executable, "-u", __file__], env = env, stdout = subprocess.PIPE,
                           stderr = subprocess.STDOUT, text = True, start_new_session = True)
    try:
        out = run.communicate(timeout = 300)[0]
    except subprocess.TimeoutExpired:
        os.killpg(run.pid, signal.SIGKILL)  # the hung workers too
        out = "HUNG\n" + run.communicate()[0]
    done = [line.split()[1] for line in out.splitlines() if line.startswith("OK ")]
    assert run.returncode == 0 and set(done) == {"DataLoader", "map", "rewards"}, out[-4000:]


@pytest.mark.parametrize("given, want", [(None, None if WINDOWS else "false"), ("true", "true"), ("false", "false")])
def test_importing_unsloth_zoo_leaves_the_threads_on_only_where_nothing_forks(given, want):
    env = {k: v for k, v in os.environ.items() if k != ENV}
    if given is not None:
        env[ENV] = given
    code = f"import os, unsloth_zoo; print('VALUE', os.environ.get({ENV!r}))"
    run = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = 600)
    assert f"VALUE {want}" in run.stdout, run.stdout[-500:] + run.stderr[-2000:]


if __name__ == "__main__":
    _run_workers()
