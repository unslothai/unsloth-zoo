# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import time
import tokenize

import pytest

import unsloth_zoo.compiler as compiler


def _count_tokenize(monkeypatch):
    calls = []
    real = tokenize.generate_tokens

    def counting(readline):
        calls.append(1)
        return real(readline)

    monkeypatch.setattr(compiler.tokenize, "generate_tokens", counting)
    return calls


_CLASS_SOURCE = (
    "class UnslothSFTTrainer(SFTTrainer):\n"
    "    def __init__(self, model, args = None, **kwargs):\n"
    '        x = f"{{literal}} {model}"\n'
    "        y = 1 + \\\n"
    "            2\n"
    "        super().__init__(model, args, **kwargs)\n"
)


def test_class_source_does_not_tokenize(monkeypatch):
    calls = _count_tokenize(monkeypatch)
    assert compiler._rewrite_kwargs_param(_CLASS_SOURCE, "UnslothSFTTrainer") == (
        _CLASS_SOURCE,
        None,
    )
    assert calls == []


@pytest.mark.parametrize(
    "source",
    [
        "def f(a, kwargs, **kwargs):\n    return a\n",
        "def  f (a, kwargs, **kwargs):\n    return a\n",
        "def \\\nf(a, kwargs, **kwargs):\n    return a\n",
        "def\t\\\r\n f(a, kwargs, **kwargs):\r\n    return a\r\n",
        "async def f(kwargs, **kwargs):\n    pass\n",
        "class A:\n    def f(self, kwargs, **kwargs):\n        pass\n",
        "def f(a,\tkwargs, **kwargs):\n    pass\n",
        "def f(\n    a,\n    kwargs,\n    **kwargs,\n):\n    '''doc'''\n    return a\n",
    ],
)
def test_renames(source):
    new_source, alias = compiler._rewrite_kwargs_param(source, "f")
    assert alias == "kwargs_"
    assert "kwargs_" in new_source


@pytest.mark.parametrize(
    "source",
    [
        "def g(kwargs, **kwargs):\n    pass\n",
        "s = 'def f1(kwargs, **kwargs)'\n",
        "def f(a, **kwargs):\n    x = f'{{a}} {b}'  \n    y = 1 + \\\n\\\n 2\n",
        "def f(a, kwargs, **kwargs",
        "x = 1\n   ",
        "def forward(self, x, **kwargs):\n    " + "#" * 5000 + "\n    return x\n",
    ],
)
def test_no_rename_returns_source_unchanged(source):
    # untokenize is not the identity on every Python, so no rename must mean the input back.
    start = time.perf_counter()
    assert compiler._rewrite_kwargs_param(source, "f") == (source, None)
    assert time.perf_counter() - start < 1.0


def test_later_def_without_collision_keeps_alias():
    source = (
        "def f(a, kwargs, **kwargs):\n    return kwargs\n"
        "def f(b, **kwargs):\n    return b\n"
    )
    new_source, alias = compiler._rewrite_kwargs_param(source, "f")
    assert alias == "kwargs_"
    assert "def f(a, kwargs_, **kwargs)" in new_source
