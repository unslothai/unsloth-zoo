# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# torch 2.10's dynamic create_block_mask graph gave block counts of 2 for one-block lengths (gpt-oss
# illegal memory access); compiled_create_block_mask must match the eager builder there.
from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

NAMES = ("kv_num_blocks", "q_num_blocks", "full_kv_num_blocks", "full_q_num_blocks")
# Two long lengths make the compiled builder dynamic; the short ones then hit the one-block case.
LONG_THEN_SHORT = (512, 700, 100, 64, 128, 129, 300)
FAKE_CUDA_MEMORY = 8 << 30


def _utils_on_a_fake_cuda_device(utils):
    # The module reads its kernel options from the CUDA devices at import and turns itself off without one.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(total_memory = FAKE_CUDA_MEMORY))
        spec = importlib.util.spec_from_file_location(utils.__name__, utils.__file__)
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
    return fresh


def _utils():
    from unsloth_zoo.flex_attention import utils
    if not utils.HAS_FLEX_ATTENTION and not torch.cuda.is_available():
        utils = _utils_on_a_fake_cuda_device(utils)
    if not utils.HAS_FLEX_ATTENTION:
        pytest.skip("no flex attention")
    return utils


def test_one_block_lengths_build_eagerly(monkeypatch):
    utils = _utils()
    monkeypatch.setattr(utils, "_ONE_BLOCK_MISCOMPILE", True, raising = False)
    BS = utils.FLEX_ATTENTION_BLOCK_SIZE
    assert not utils._compile_block_mask(4, 64, BS, BS)
    assert not utils._compile_block_mask(None, None, 1, 4096)
    assert utils._compile_block_mask(4, 64, BS + 1, BS + 1)
    assert utils._compile_block_mask(64, 64, 1, 1 << 20)
    # The cap counts the block-padded mask (8 x 64 x 128 x 32768).
    assert utils._compile_block_mask(8, 64, 1, 32768)


def test_one_block_follows_an_explicit_block_size(monkeypatch):
    """The miscompile hits one block of the BLOCK_SIZE in use; a (Q, KV) pair counts each side."""
    utils = _utils()
    monkeypatch.setattr(utils, "_ONE_BLOCK_MISCOMPILE", True, raising = False)
    assert not utils._compile_block_mask(4, 64, 64, 64, 64)
    assert utils._compile_block_mask(4, 64, 65, 65, 64)
    assert not utils._compile_block_mask(4, 64, 200, 200, 256)
    assert not utils._compile_block_mask(4, 64, 100, 1000, (128, 64))
    assert utils._compile_block_mask(4, 64, 129, 65, (128, 64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "flex attention block masks need CUDA")
def test_compiled_block_mask_matches_eager_after_going_dynamic():
    utils = _utils()
    from torch.nn.attention.flex_attention import create_block_mask as eager_create_block_mask
    torch._dynamo.reset()

    def causal(b, h, q, kv):
        return q >= kv

    for L in LONG_THEN_SHORT:
        got = utils.compiled_create_block_mask(causal, 4, 64, L, L, device = "cuda")
        ref = eager_create_block_mask(causal, 4, 64, L, L, device = "cuda")
        for name in NAMES:
            a, b = getattr(got, name), getattr(ref, name)
            if a is None and b is None:
                continue
            assert torch.equal(a, b), f"L={L} {name}: {a.flatten()[:4].tolist()} vs {b.flatten()[:4].tolist()}"


def test_fixed_torch_keeps_the_compiled_builder(monkeypatch):
    """torch 2.13+ does not miscompile one-block lengths: no dense O(M x N) mask there."""
    utils = _utils()
    monkeypatch.setattr(utils, "_ONE_BLOCK_MISCOMPILE", False, raising = False)
    BS = utils.FLEX_ATTENTION_BLOCK_SIZE
    assert utils._compile_block_mask(4, 64, BS, BS)
    assert utils._compile_block_mask(None, None, 1, 4096)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "flex attention block masks need CUDA")
def test_block_mask_inside_an_outer_compile_matches_eager():
    """A compiled caller must not trace the one-block build into its own (miscompiled) graph."""
    utils = _utils()
    from torch.nn.attention.flex_attention import create_block_mask as eager_create_block_mask
    torch._dynamo.reset()

    def causal(b, h, q, kv):
        return q >= kv

    def outer(x):
        m = utils.compiled_create_block_mask(causal, 4, 64, x.shape[0], x.shape[0], device = "cuda")
        return tuple(getattr(m, name) for name in NAMES)

    compiled = torch.compile(outer)  # automatic dynamic: the second length recompiles dynamic
    try:
        for L in LONG_THEN_SHORT:
            got = compiled(torch.empty(L, device = "cuda"))
            ref = eager_create_block_mask(causal, 4, 64, L, L, device = "cuda")
            for name, a in zip(NAMES, got):
                b = getattr(ref, name)
                if a is None and b is None:
                    continue
                assert torch.equal(a, b), f"L={L} {name}: {a.flatten()[:4].tolist()} vs {b.flatten()[:4].tolist()}"
    finally:
        torch._dynamo.reset()


@pytest.fixture
def transformers_masks(monkeypatch):
    """patch_transformers_masks on a torch that miscompiles one-block lengths; yields (masking_utils, flex utils, patch)
    and restores the patched transformers modules afterwards."""
    masking_utils = pytest.importorskip("transformers.masking_utils")
    if not hasattr(masking_utils, "flex_attention_mask"):
        pytest.skip("transformers without flex attention masks")
    import transformers.generation.utils as generation_utils
    from unsloth_zoo import flex_attention
    from unsloth_zoo.temporary_patches.misc import patch_transformers_masks

    utils = _utils()
    monkeypatch.setattr(utils, "_ONE_BLOCK_MISCOMPILE", True)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setattr(flex_attention, "utils", utils)
    saved = {module: dict(vars(module)) for module in (masking_utils, generation_utils)}

    def patch():
        masking_utils.__dict__.pop("__unsloth_mask_patch__", None)
        patch_transformers_masks()

    try:
        yield masking_utils, utils, patch
    finally:
        for module, before in saved.items():
            for name in set(vars(module)) - set(before):
                delattr(module, name)
            for name, value in before.items():
                if vars(module).get(name, object()) is not value:
                    setattr(module, name, value)


def _assert_same_block_counts(got, ref, length):
    for name in NAMES:
        a, b = getattr(got, name), getattr(ref, name)
        if a is None and b is None:
            continue
        assert torch.equal(a, b), f"L={length} {name}: {a.flatten()[:4].tolist()} vs {b.flatten()[:4].tolist()}"


def test_transformers_one_block_masks_skip_the_compiled_builder(transformers_masks):
    """transformers builds Flex masks with create_block_mask(_compile = True); one-block lengths must build eagerly."""
    masking_utils, utils, patch = transformers_masks
    from torch.nn.attention.flex_attention import create_block_mask as eager_create_block_mask
    compiled_lengths = []

    def compiled_create_block_mask(mask_mod, B, H, Q_LEN, KV_LEN, device = None, **kwargs):
        compiled_lengths.append(Q_LEN)
        return eager_create_block_mask(mask_mod, B, H, Q_LEN, KV_LEN, device = device)

    masking_utils.create_block_mask = compiled_create_block_mask
    patch()
    for L in LONG_THEN_SHORT:
        got = masking_utils.flex_attention_mask(batch_size = 2, q_length = L, kv_length = L, device = "cpu")
        ref = eager_create_block_mask(masking_utils.causal_mask_function, 2, None, L, L, device = "cpu")
        _assert_same_block_counts(got, ref, L)
    assert compiled_lengths == [L for L in LONG_THEN_SHORT if L > utils.FLEX_ATTENTION_BLOCK_SIZE]


TORCH_ARGUMENTS = ("mask_mod", "B", "H", "Q_LEN", "KV_LEN", "device", "BLOCK_SIZE", "_compile")


@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize(
    "length, block_size, compiled",
    [(300, 128, True), (64, 128, False), (100, 64, True), (64, 64, False), (200, 256, False)],
)
def test_transformers_create_block_mask_keeps_torch_arguments(transformers_masks, positional, length, block_size, compiled):
    """Calls in torch's create_block_mask(mask_mod, B, H, Q_LEN, KV_LEN, device, BLOCK_SIZE, _compile) form keep working,
    reach the compiled builder unchanged, and build one block of the given BLOCK_SIZE eagerly."""
    masking_utils, _, patch = transformers_masks
    from torch.nn.attention.flex_attention import create_block_mask as eager_create_block_mask
    calls = []

    def compiled_create_block_mask(*args, **kwargs):
        calls.append((args, kwargs))
        call = {**dict(zip(TORCH_ARGUMENTS, args)), **kwargs}
        call.pop("_compile", None)
        return eager_create_block_mask(**call)

    masking_utils.create_block_mask = compiled_create_block_mask
    patch()
    causal = masking_utils.causal_mask_function
    if positional:
        args, kwargs = (causal, 2, None, length, length, "cpu", block_size, True), {}
    else:
        args = (causal,)
        kwargs = dict(B = 2, H = None, Q_LEN = length, KV_LEN = length, device = "cpu", BLOCK_SIZE = block_size, _compile = True)
    got = masking_utils.create_block_mask(*args, **kwargs)
    ref = eager_create_block_mask(causal, 2, None, length, length, device = "cpu", BLOCK_SIZE = block_size)
    assert got.BLOCK_SIZE == ref.BLOCK_SIZE
    _assert_same_block_counts(got, ref, length)
    assert calls == ([(args, kwargs)] if compiled else [])


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "flex attention block masks need CUDA")
def test_transformers_block_mask_matches_eager_after_a_long_batch(transformers_masks):
    """Gemma 3 on flex: a batch of 128 tokens or fewer after a longer one got block counts read past the buffer."""
    masking_utils, _, patch = transformers_masks
    from torch.nn.attention.flex_attention import create_block_mask as eager_create_block_mask
    patch()
    torch._dynamo.reset()
    try:
        for L in LONG_THEN_SHORT:
            got = masking_utils.flex_attention_mask(batch_size = 2, q_length = L, kv_length = L, device = "cuda")
            ref = eager_create_block_mask(masking_utils.causal_mask_function, 2, None, L, L, device = "cuda")
            _assert_same_block_counts(got, ref, L)
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "flex attention block masks need CUDA")
@pytest.mark.parametrize("block_size", [64, 256, (128, 64)])
def test_transformers_block_mask_with_a_block_size_matches_eager(transformers_masks, block_size):
    """With an explicit BLOCK_SIZE the compiled builder goes wrong on one block of that size (64 at 40 and 64 tokens,
    256 at every length up to 256)."""
    masking_utils, _, patch = transformers_masks
    from torch.nn.attention.flex_attention import create_block_mask as eager_create_block_mask
    patch()
    causal = masking_utils.causal_mask_function
    torch._dynamo.reset()
    try:
        for L in (512, 700, 40, 64, 65, 100, 128, 200, 256, 300):
            got = masking_utils.create_block_mask(causal, 2, None, L, L, "cuda", block_size, True)
            ref = eager_create_block_mask(causal, 2, None, L, L, device = "cuda", BLOCK_SIZE = block_size)
            _assert_same_block_counts(got, ref, L)
    finally:
        torch._dynamo.reset()
