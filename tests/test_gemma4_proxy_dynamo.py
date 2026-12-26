# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy
import pickle

import pytest
import torch

from unsloth_zoo.temporary_patches import gemma4 as g4


class _Cfg:
    def __init__(self):
        self.num_kv_shared_layers = 0
        self.hidden_size = 8
        self.final_logit_softcapping = 30.0
        self.layer_types = ["sliding_attention", "full_attention"]


def _count_breaks(fn, *args):
    from torch._dynamo.utils import counters
    torch._dynamo.reset()
    counters.clear()
    out = torch.compile(fn, backend = "eager")(*args)
    n = sum(counters["graph_break"].values()) + sum(counters["unimplemented"].values())
    return out, n


def test_proxy_reads_trace_without_graph_break():
    cfg = _Cfg()

    def f(x):
        p = g4._Gemma4KVSharedSafeProxy(cfg)
        y = x * p.hidden_size + p.final_logit_softcapping
        if hasattr(p, "num_kv_shared_layers"):
            y = y + 1000
        if "layer_types" in p and "num_kv_shared_layers" not in p:
            y = y + len(p.layer_types)
        return y + p.get_text_config().hidden_size

    x = torch.ones(3)
    out, n = _count_breaks(f, x)
    assert torch.equal(out, f(x))
    assert torch.equal(out, x * 8 + 30.0 + 2 + 8)
    assert n == 0, f"{n} graph breaks / abandoned frames from _Gemma4KVSharedSafeProxy"


def test_proxy_semantics_unchanged():
    cfg = _Cfg()
    p = g4._Gemma4KVSharedSafeProxy(cfg)
    assert not hasattr(p, "num_kv_shared_layers")
    assert p.hidden_size == 8 and p.get_text_config() is p
    assert p == g4._Gemma4KVSharedSafeProxy(cfg) and p == cfg
    assert hash(p) == hash(cfg) and bool(p)
    assert "_Cfg" in repr(p)
    bare = g4._Gemma4KVSharedSafeProxy.__new__(g4._Gemma4KVSharedSafeProxy)
    with pytest.raises(AttributeError):
        bare.hidden_size
    c = copy.copy(p)
    assert c.hidden_size == 8 and not hasattr(c, "num_kv_shared_layers")
    pk = pickle.loads(pickle.dumps(p))
    assert pk.hidden_size == 8 and not hasattr(pk, "num_kv_shared_layers")


def test_proxy_writes_reach_the_real_config():
    # TRL's SFTTrainer sets pad_token_id on get_text_config(), which is the proxy.
    cfg = _Cfg()
    p = g4._Gemma4KVSharedSafeProxy(cfg)
    p.pad_token_id = 7
    assert cfg.pad_token_id == 7 and p.pad_token_id == 7
    del p.pad_token_id
    assert not hasattr(cfg, "pad_token_id")
    assert p._real is cfg and not hasattr(p, "num_kv_shared_layers")
