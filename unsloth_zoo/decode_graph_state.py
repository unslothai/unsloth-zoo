# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Per-thread scopes for CUDA graph decoding; kernels must match across eager warm-up, capture and eager steps."""

__all__ = [
    "graph_generate",
    "graph_decode_step",
    "in_graph_generate",
    "in_graph_decode_step",
]

import threading


class _State(threading.local):
    generate = 0
    step = 0


_TLS = _State()


class _Scope:
    __slots__ = ("_name",)

    def __init__(self, name):
        self._name = name

    def __enter__(self):
        setattr(_TLS, self._name, getattr(_TLS, self._name) + 1)
        return self

    def __exit__(self, *exc):
        setattr(_TLS, self._name, getattr(_TLS, self._name) - 1)
        return False


def graph_generate():
    return _Scope("generate")


def graph_decode_step():
    return _Scope("step")


def in_graph_generate():
    return _TLS.generate > 0


def in_graph_decode_step():
    return _TLS.step > 0 and _TLS.generate > 0
