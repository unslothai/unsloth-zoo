# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""unsloth_zoo/fake_tensor_kinds.py: the FakeTensor cache checks its entries with one tensor per kind, the graphs stay."""

import torch

from unsloth_zoo.fake_tensor_kinds import patch_fake_tensor_kinds


def _decorated(monkeypatch, wrap):
    """torch's own check back in place, `wrap` around the function that builds a tensor."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    info = FakeTensorMode._get_output_info_for_cache_entry
    monkeypatch.setattr(FakeTensorMode, "_get_output_info_for_cache_entry", getattr(info, "__wrapped__", info))
    monkeypatch.setattr(FakeTensorMode, "_output_from_cache_entry", wrap(FakeTensorMode._output_from_cache_entry))
    return FakeTensorMode


def test_the_reused_tensors_have_the_dispatch_keys_of_the_real_ones(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode, FakeTensor

    built = []

    def count(build):
        def counted(mode, *args):
            built.append(build(mode, *args))
            return built[-1]
        return counted

    def graph(function, x):
        code = []
        def backend(gm, example_inputs):
            code.append(gm.code)
            return gm
        from torch._dynamo.backends.common import aot_autograd
        torch.compile(function, backend = aot_autograd(fw_compiler = backend, bw_compiler = backend), dynamic = True)(x).sum().backward()
        return code

    def function(x):
        y = x.view(x.shape[0], -1, 4).transpose(1, 2)
        z = torch.complex(y.float(), y.float()).conj()
        return (torch.view_as_real(z.resolve_conj()).sum(-1) + y[:, :1].expand_as(y) * 2).to(x.dtype).softmax(-1)

    def x(): return torch.randn(3, 8, requires_grad = True)

    mode = _decorated(monkeypatch, count)
    plain, plain_count = graph(function, x()), len(built)
    torch._dynamo.reset()
    mode.cache_clear() if hasattr(mode, "cache_clear") else None
    built.clear()
    assert patch_fake_tensor_kinds()
    # Every reused answer against the tensor torch would have built.
    patched = FakeTensorMode._get_output_info_for_cache_entry
    cells = dict(zip(patched.__code__.co_freevars, patched.__closure__))
    reuse, wrong, asked = cells["reuse"].cell_contents, [], []
    build = cells["reuse"].cell_contents.__closure__[reuse.__code__.co_freevars.index("build")].cell_contents

    def compare(owner, *args):
        got = reuse(owner, *args)
        asked.append(got)
        if isinstance(got, FakeTensor):
            count_before = len(built)
            if torch._C._dispatch_key_set(got) != torch._C._dispatch_key_set(build(owner, *args)):
                wrong.append(args)
            del built[count_before:]
        return got

    cells["reuse"].cell_contents = compare
    fast = graph(function, x())
    cells["reuse"].cell_contents = reuse
    assert fast == plain
    assert asked and not wrong
    assert len(built) < plain_count


def test_a_cache_hit_still_builds_its_own_tensor():
    from torch._subclasses.fake_tensor import FakeTensorMode

    assert patch_fake_tensor_kinds()
    FakeTensorMode.cache_clear()
    with FakeTensorMode() as mode:
        a, b, c = torch.ones(2, 3), torch.ones(4, 5), torch.ones(2, 3)
        results = [x + 1 for x in (a, b, c, a)]
    assert [tuple(r.shape) for r in results] == [(2, 3), (4, 5), (2, 3), (2, 3)]
    assert len({id(r) for r in results}) == 4
    assert "_output_from_cache_entry" not in mode.__dict__


def test_a_torch_that_uses_the_tensor_otherwise_is_left_alone(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    info = FakeTensorMode._get_output_info_for_cache_entry
    monkeypatch.setattr(FakeTensorMode, "_get_output_info_for_cache_entry", getattr(info, "__wrapped__", info))
    monkeypatch.setattr("inspect.getsource", lambda _: "synth_output = self._output_from_cache_entry(a); use(synth_output.shape)")
    assert not patch_fake_tensor_kinds()


def test_the_kept_tensors_hold_no_other_storage():
    from torch._subclasses.fake_tensor import FakeTensorMode

    assert patch_fake_tensor_kinds()
    FakeTensorMode.cache_clear()
    with FakeTensorMode() as mode:
        a = torch.ones(2, 3)
        views = [a.view(3, 2), a[:1], a.t()]
    kept = mode.__dict__["_unsloth_tensor_kinds"].values()
    assert kept and views
    assert all(tuple(t.shape) == (1,) for t in kept)


def test_off_switch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FASTER_TRACING", "0")
    assert not patch_fake_tensor_kinds()
