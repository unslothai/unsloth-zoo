# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Restoring via object.__setattr__ left a __dict__ shadow that breaks FSDP2's swaps."""

import torch
import torch.nn as nn

from unsloth_zoo.temporary_patches.moe_utils import swap_moe_weights_for_call


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.zeros(2, 8, 4), requires_grad = False)
        self.down_proj = nn.Parameter(torch.zeros(2, 4, 4), requires_grad = False)


def test_swap_does_not_shadow_registered_parameters():
    experts = _Experts()
    dense_gu, dense_dn = torch.ones(2, 8, 4), torch.ones(2, 4, 4)
    seen = {}

    def forward_fn(module, x):
        seen["gu"] = module.gate_up_proj
        seen["dn"] = module.down_proj
        return x + 1

    out = swap_moe_weights_for_call(experts, dense_gu, dense_dn, forward_fn, torch.zeros(1))
    assert out.item() == 1
    assert seen["gu"] is dense_gu and seen["dn"] is dense_dn
    assert "gate_up_proj" not in experts.__dict__
    assert "down_proj" not in experts.__dict__
    assert set(dict(experts.named_parameters())) == {"gate_up_proj", "down_proj"}
    # FSDP2's unsafe_setattr_param replaces the registered Parameter like this.
    replacement = nn.Parameter(torch.full((2, 8, 4), 3.0), requires_grad = False)
    experts._parameters["gate_up_proj"] = replacement
    assert experts.gate_up_proj is replacement


def test_swap_restores_plain_instance_attributes_and_raises_through():
    experts = nn.Module()
    plain_gu, plain_dn = torch.zeros(1), torch.zeros(2)
    experts.gate_up_proj = plain_gu
    experts.down_proj = plain_dn

    def boom(module, x):
        assert module.gate_up_proj is not plain_gu
        raise RuntimeError("inner")

    try:
        swap_moe_weights_for_call(experts, torch.ones(1), torch.ones(2), boom, None)
    except RuntimeError as error:
        assert str(error) == "inner"
    else:
        raise AssertionError("expected the forward's error")
    assert experts.__dict__["gate_up_proj"] is plain_gu
    assert experts.__dict__["down_proj"] is plain_dn


import pytest

from unsloth_zoo.temporary_patches.moe_utils import _torch_version_tuple

# torch < 2.5 Dynamo ignores the `_parameters` swap, so it swaps through __dict__.
_FULLGRAPH_SWAP = _torch_version_tuple() >= (2, 5)


@pytest.mark.parametrize("backend", ["eager", "aot_eager", "inductor"])
@pytest.mark.parametrize("fullgraph", [False, True])
def test_compiled_swap_computes_with_and_backprops_into_the_swapped_weights(backend, fullgraph):
    if fullgraph and not _FULLGRAPH_SWAP:
        pytest.skip("torch < 2.5 swaps through __dict__, which graph-breaks")
    experts = _Experts()
    originals = dict(experts._parameters)

    def forward_fn(module, x):
        return (x @ module.gate_up_proj[0].T).sum() + module.down_proj.sum()

    call = torch.compile(
        lambda x, gu, dn: swap_moe_weights_for_call(experts, gu, dn, forward_fn, x) * 2,
        backend = backend,
        fullgraph = fullgraph,
    )
    torch._dynamo.reset()
    try:
        x = torch.ones(3, 4)
        gu = torch.ones(2, 8, 4, requires_grad = True)
        dn = torch.ones(2, 4, 4, requires_grad = True)
        out = call(x, gu, dn)
        assert out.item() == 256.0
        out.backward()
        assert gu.grad is not None and gu.grad.sum().item() == 192.0
        assert dn.grad is not None and dn.grad.sum().item() == 64.0
        assert all(experts._parameters[n] is p for n, p in originals.items())
        assert "gate_up_proj" not in experts.__dict__ and "down_proj" not in experts.__dict__
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not _FULLGRAPH_SWAP, reason = "torch < 2.5 swaps through __dict__, which graph-breaks")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_swap_traces_fullgraph_and_restores_under_compile(backend, dynamic):
    from torch._dynamo.utils import counters

    experts = _Experts()
    original_gu = experts._parameters["gate_up_proj"]
    original_dn = experts._parameters["down_proj"]

    def forward_fn(module, x):
        return (x @ module.gate_up_proj[0].T).sum() + module.down_proj.sum()

    @torch.compile(backend = backend, fullgraph = True, dynamic = dynamic)
    def call(x, gu, dn):
        return swap_moe_weights_for_call(experts, gu, dn, forward_fn, x) * 2

    torch._dynamo.reset()
    counters.clear()
    try:
        for rows in (3, 5, 9):
            gu = torch.randn(2, 8, 4, requires_grad = True)
            dn = torch.randn(2, 4, 4, requires_grad = True)
            x = torch.randn(rows, 4)
            out = call(x, gu, dn)
            torch.testing.assert_close(out, 2 * ((x @ gu[0].T).sum() + dn.sum()))
            out.backward()
            assert gu.grad is not None and dn.grad is not None
            assert "gate_up_proj" not in experts.__dict__
            assert "down_proj" not in experts.__dict__
            assert experts._parameters["gate_up_proj"] is original_gu
            assert experts._parameters["down_proj"] is original_dn
            assert experts.gate_up_proj is original_gu and experts.down_proj is original_dn
        breaks = dict(counters["graph_break"])
    finally:
        torch._dynamo.reset()
    assert sum(breaks.values()) == 0, breaks


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("fullgraph", [False, True])
def test_compiled_swap_keeps_parameters_registered(backend, fullgraph):
    # torch 2.12 replayed a traced `__dict__.pop` as DELETE_ATTR, unregistering Parameters.
    if fullgraph and not _FULLGRAPH_SWAP:
        pytest.skip("torch < 2.5 swaps through __dict__, which graph-breaks")
    experts = _Experts()
    originals = dict(experts._parameters)

    def forward_fn(module, x):
        return x * module.gate_up_proj.sum() + module.down_proj.sum()

    call = torch.compile(
        lambda x: swap_moe_weights_for_call(experts, torch.ones(2, 8, 4), torch.ones(2, 4, 4), forward_fn, x),
        backend = backend,
        fullgraph = fullgraph,
    )
    torch._dynamo.reset()
    try:
        for _ in range(3):
            out = call(torch.ones(1))
            assert out.item() == 64 + 32
            assert list(experts._parameters) == ["gate_up_proj", "down_proj"]
            assert all(experts._parameters[n] is p for n, p in originals.items())
            assert set(dict(experts.named_parameters())) == set(originals)
            assert "gate_up_proj" not in experts.__dict__ and "down_proj" not in experts.__dict__
    finally:
        torch._dynamo.reset()
