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

import inspect
import itertools
import types

import pytest
import torch


def _fs():
    from unsloth_zoo.flex_attention import flash_sink

    return flash_sink


def _cuda_sm8x():
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] >= 8
    )


def _VARLEN_OK():
    return _fs()._VARLEN_LSE_PACKED


def test_padding_layout_cpu():
    fs = _fs()
    ones = torch.ones(2, 8, dtype = torch.long)
    assert fs._padding_layout(ones, 8) is None
    left = ones.clone(); left[0, :3] = 0
    keep, cu, max_len = fs._padding_layout(left, 8)
    assert cu.tolist() == [0, 5, 13] and max_len == 8
    assert keep.tolist() == [3, 4, 5, 6, 7] + list(range(8, 16))
    right = ones.clone(); right[1, 6:] = 0
    keep, cu, max_len = fs._padding_layout(right, 8)
    assert cu.tolist() == [0, 8, 14] and keep.tolist() == list(range(14))
    hole = ones.clone(); hole[0, 3] = 0
    assert fs._padding_layout(hole, 8) is False
    empty = ones.clone(); empty[1] = 0
    assert fs._padding_layout(empty, 8) is False
    # in-place edits must not hit the cache
    ones[0, :2] = 0
    assert fs._padding_layout(ones, 8) is not None


def test_not_engaged_off_cuda_or_when_disabled(monkeypatch):
    fs = _fs()
    q = torch.randn(1, 4, 16, 64, dtype = torch.bfloat16)
    assert fs.flash_sink_attention_available(q, 64) is False
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "0")
    assert fs.flash_sink_attention_available(q, 64) is False


def test_padded_batch_stays_on_flex_without_packed_varlen_lse(monkeypatch):
    fs = _fs()
    monkeypatch.setattr(fs, "_VARLEN_LSE_PACKED", False)
    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)
    attn = types.SimpleNamespace(sinks = torch.zeros(4), scaling = 0.125, sliding_window = None)
    q = torch.randn(2, 4, 8, 64, dtype = torch.bfloat16)
    mask = torch.ones(2, 8, dtype = torch.long)
    mask[0, :3] = 0
    before = fs.FLASH_SINK_STATS["fallback"]
    assert fs.flash_attention_with_sink_or_none(attn, q, q, q, mask) is None
    assert fs.FLASH_SINK_STATS["fallback"] == before + 1


def test_counters_do_not_recompile(monkeypatch):
    fs = _fs()
    from torch._dynamo.utils import counters

    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)
    monkeypatch.setattr(fs, "flash_attention_with_sink", lambda q, k, v, sinks, **kw: q * 2)
    attn = types.SimpleNamespace(sinks = torch.zeros(4), scaling = 0.125, sliding_window = None)
    torch._dynamo.reset()
    counters.clear()
    f = torch.compile(lambda q: fs.flash_attention_with_sink_or_none(attn, q, q, q, None), backend = "eager")
    q = torch.randn(1, 4, 8, 16)
    for _ in range(4):
        f(q)
    assert counters["stats"]["unique_graphs"] == 1

def test_auto_policy_by_capability(monkeypatch):
    fs = _fs()
    # Host independent: a CPU, ROCm or Windows wheel must not decide the capability table.
    monkeypatch.setattr(fs, "_HAS_WINDOW", True)
    monkeypatch.setattr(fs, "_FLASH_BUILT", True)
    monkeypatch.setattr(fs, "_IS_ROCM", False)
    monkeypatch.delenv("UNSLOTH_FLASH_SINK_ATTENTION", raising = False)
    fake = types.SimpleNamespace(is_cuda = True, dtype = torch.bfloat16, device = "cuda")
    for cap, layers in (((8, 0), True), ((8, 9), "full"), ((12, 0), "full"), ((8, 6), False), ((9, 0), False), ((10, 0), False), ((7, 5), False)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None, cap = cap: cap)
        assert fs._auto_policy("cuda") == layers
        assert fs.flash_sink_attention_available(fake, 64) is (layers is not False)
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "1")
    assert fs.flash_sink_attention_available(fake, 64) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (9, 0))
    assert fs.flash_sink_attention_available(fake, 64) is True


def _fresh_flash_sink():
    # A separate copy: the build gates are read once at import.
    import importlib.util, os, sys
    import unsloth_zoo.flex_attention as FA

    name = "unsloth_zoo.flex_attention._flash_sink_probe"
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(FA.__file__), "flash_sink.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _fake_cuda_query():
    return types.SimpleNamespace(is_cuda = True, dtype = torch.bfloat16, device = torch.device("cuda:0"))


def _cuda_wheel(monkeypatch):
    # A CUDA tagged wheel whatever the host build is (+rocm or +cpu tags, torch < 2.5 without the build probe).
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "__version__", torch.__version__.split("+")[0] + "+cu128")


def test_gate_needs_a_flash_attention_build(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FLASH_SINK_ATTENTION", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 9))
    _cuda_wheel(monkeypatch)
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: True, raising = False)
    fs = _fresh_flash_sink()
    monkeypatch.setattr(fs, "_HAS_WINDOW", True)
    assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is True
    # CUDA wheels built without FlashAttention (MSVC): the native op throws, so stay on flex.
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: False, raising = False)
    fs = _fresh_flash_sink()
    monkeypatch.setattr(fs, "_HAS_WINDOW", True)
    assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is False
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "1")
    assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is False


def test_gate_without_build_probe_asks_sdpa(monkeypatch):
    # torch 2.4 (the declared floor) has the windowed flash ops but no is_flash_attention_available: a Linux build can
    # still lack FlashAttention, so SDPA's own flash gate (build and GPU) decides, once per device.
    monkeypatch.delenv("UNSLOTH_FLASH_SINK_ATTENTION", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 0))
    _cuda_wheel(monkeypatch)
    monkeypatch.delattr(torch.backends.cuda, "is_flash_attention_available", raising = False)
    fs = _fresh_flash_sink()
    assert fs._flash_attention_built() is None and fs._FLASH_BUILT is None
    monkeypatch.setattr(fs, "_HAS_WINDOW", True)
    asked = []
    gate = [False]
    monkeypatch.setattr(fs, "_sdpa_flash_gate", lambda device: asked.append(device) or gate[0])
    assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is False
    assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is False
    assert asked == [torch.device("cuda", 0)]
    fs._FLASH_RUNS_ON.clear()
    gate[0] = True
    assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is True
    monkeypatch.setattr(fs, "_sdpa_flash_gate", lambda device: 1 / 0)
    fs._FLASH_RUNS_ON.clear()
    assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is False
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: False, raising = False)
    assert fs._flash_attention_built() is False


def test_gate_rejects_rocm_version_tag_without_hip(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: True, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.14.0+rocm7.14.0")
    fs = _fresh_flash_sink()
    monkeypatch.setattr(fs, "_HAS_WINDOW", True)
    for mode, cap in (("auto", (12, 0)), ("auto", (8, 0)), ("1", (11, 5))):
        monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", mode)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None, cap = cap: cap)
        assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is False


def _padded_mask(length):
    mask = torch.ones(2, length, dtype = torch.long)
    mask[1, :3] = 0
    return mask


def _attn_stub():
    return types.SimpleNamespace(sinks = torch.zeros(4), scaling = 0.125, sliding_window = None, training = True)


def test_inference_mode_masks_do_not_break_training(monkeypatch):
    fs = _fs()
    monkeypatch.setattr(fs, "_VARLEN_LSE_PACKED", True)
    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)
    monkeypatch.setattr(fs, "flash_attention_with_sink", lambda q, k, v, sinks, **kw: q * 2)
    attn = _attn_stub()
    q = torch.randn(2, 4, 8, 64, requires_grad = True)
    # Mask created under inference_mode (no version counter), used with gradients.
    with torch.inference_mode():
        inference_mask = _padded_mask(8)
    before = fs.FLASH_SINK_STATS["varlen"]
    out = fs.flash_attention_with_sink_or_none(attn, q, q, q, inference_mask)
    assert out is not None and fs.FLASH_SINK_STATS["varlen"] == before + 1
    out.sum().backward()


def test_mask_seen_under_inference_mode_then_reused_with_gradients(monkeypatch):
    fs = _fs()
    monkeypatch.setattr(fs, "_VARLEN_LSE_PACKED", True)
    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)
    monkeypatch.setattr(fs, "flash_attention_with_sink", lambda q, k, v, sinks, **kw: q * 2)
    attn = _attn_stub()
    q = torch.randn(2, 4, 8, 64, requires_grad = True)
    mask = _padded_mask(8)
    with torch.inference_mode():
        fs.flash_attention_with_sink_or_none(attn, q.detach(), q.detach(), q.detach(), mask)
    fs.flash_attention_with_sink_or_none(attn, q, q, q, mask).sum().backward()
    assert q.grad is not None


def test_mask_cache_is_keyed_on_q_len():
    fs = _fs()
    mask = _padded_mask(8)
    assert fs._padding_layout(mask, 7) is False
    keep, cu, max_len = fs._padding_layout(mask, 8)
    assert cu.tolist() == [0, 8, 13] and max_len == 8
    assert fs._padding_layout(mask, 7) is False


@pytest.mark.parametrize("compiled", [False, True])
def test_side_stream_keeps_tensor_masks_on_flex(monkeypatch, compiled):
    # CUDA graph capture (and the side-stream warm-up before it) must take flex for a tensor mask, also under an
    # enclosing torch.compile, which has no capture query of its own; a cached layout must never be handed out.
    fs = _fs()
    monkeypatch.setattr(fs, "_VARLEN_LSE_PACKED", True)
    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)
    monkeypatch.setattr(fs, "flash_attention_with_sink", lambda q, k, v, sinks, **kw: q * 2)
    side = [False]
    monkeypatch.setattr(fs, "_off_default_stream", lambda device: side[0], raising = False)
    attn = _attn_stub()

    def call(q, mask):
        return fs.flash_attention_with_sink_or_none(attn, q, q, q, mask)

    if compiled:
        torch._dynamo.reset()
        call = torch.compile(call, backend = "eager", dynamic = True)
    q = torch.randn(2, 4, 8, 64)
    mask = _padded_mask(8)
    assert call(q, mask) is not None  # default stream: packed, and the layout is now cached
    side[0] = True
    assert call(q, mask) is None
    assert call(q, None) is not None  # no mask: nothing read on the host, so flash stays
    side[0] = False
    assert call(q, mask) is not None


def test_decode_steps_never_reach_the_stream_routing(monkeypatch):
    # Unsloth's decode CUDA graphs capture one-token steps over a KV cache: those decline before any mask or stream
    # check, so their side-stream warm-up / capture never depends on the tensor mask routing.
    fs = _fs()
    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)

    def no_stream_query(device):
        raise AssertionError("decode step reached the stream check")

    monkeypatch.setattr(fs, "_off_default_stream", no_stream_query, raising = False)
    q = torch.randn(2, 4, 1, 64)
    kv = torch.randn(2, 4, 9, 64)
    assert fs.flash_attention_with_sink_or_none(_attn_stub(), q, kv, kv, _padded_mask(9)) is None


_PROBE_IDS = itertools.count()


def _flex_modules_on_cpu(monkeypatch):
    """Fresh copies of flex_attention.utils / attention_sink loaded on a CPU host (utils reads every GPU's memory at
    import, and with no GPU the shared modules turn flex off)."""
    import importlib
    import importlib.util
    import os
    import sys
    import unsloth_zoo.flex_attention as FA

    try:
        importlib.import_module("torch.nn.attention.flex_attention")
    except Exception:
        pytest.skip("FlexAttention needs torch 2.5+")
    # A new name per probe: Dynamo caches modules by name, so torch 2.16 would trace an earlier probe's copy.
    package = f"unsloth_zoo.flex_attention._cpu_probe_{next(_PROBE_IDS)}"
    pkg = types.ModuleType(package)
    pkg.__path__ = [os.path.dirname(FA.__file__)]
    names = [package, package + ".utils", package + ".attention_sink"]
    # Registered until teardown, not just while importing: Dynamo imports a module by name to build its guards.
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising = False)
    monkeypatch.setitem(sys.modules, package, pkg)
    # One fake GPU only while importing: later torch code must still see a CPU host.
    with pytest.MonkeyPatch.context() as fake_gpu:
        fake_gpu.setattr(torch.cuda, "device_count", lambda: 1)
        fake_gpu.setattr(torch.cuda, "get_device_properties",
                         lambda i = 0: types.SimpleNamespace(total_memory = 80 << 30, is_integrated = False))
        mods = []
        for name in ("utils", "attention_sink"):
            path = os.path.join(pkg.__path__[0], name + ".py")
            spec = importlib.util.spec_from_file_location(package + "." + name, path)
            module = importlib.util.module_from_spec(spec)
            monkeypatch.setitem(sys.modules, spec.name, module)
            spec.loader.exec_module(module)
            mods.append(module)
    utils, asink = mods
    if not utils.HAS_FLEX_ATTENTION:
        pytest.skip("FlexAttention unavailable")
    from torch.nn.attention.flex_attention import create_block_mask
    # The eager builder: no Inductor CPU compile in a unit test.
    monkeypatch.setattr(asink, "compiled_create_block_mask",
                        lambda mask_mod, bsz, head, M, N, device = "cuda":
                        create_block_mask(mask_mod, bsz, head, M, N, device = device, _compile = False))
    return asink


def _sink_oracle(q, k, v, sinks, scale, window, valid):
    """fp64 sink attention; padded queries attend to nothing (output 0, as the packed flash path scatters)."""
    q, k, v, sinks = (t.double() for t in (q, k, v, sinks))
    heads, seq = q.shape[1], q.shape[2]
    k = k.repeat_interleave(heads // k.shape[1], 1)
    v = v.repeat_interleave(heads // v.shape[1], 1)
    logits = (q @ k.transpose(-1, -2)) * scale
    i = torch.arange(seq, device = q.device)
    keep = i[:, None] >= i[None, :]
    if window:
        keep = keep & (i[:, None] - i[None, :] < window)
    valid = valid.bool()
    keep = keep[None, None] & valid[:, None, None, :] & valid[:, None, :, None]
    logits = logits.masked_fill(~keep, float("-inf"))
    sink = sinks.view(1, -1, 1, 1).expand(q.shape[0], -1, seq, 1)
    p = torch.softmax(torch.cat([logits, sink], -1), -1)[..., :-1]
    return (p @ v).transpose(1, 2)


def _mask_case(kind, bsz, seq, device = "cpu", shift = 0):
    mask = torch.ones(bsz, seq, dtype = torch.long, device = device)
    if kind == "left":
        mask[1, :seq // 3 + shift] = 0
        mask[2 % bsz, :5 + shift] = 0
    elif kind == "right":
        mask[1, seq - seq // 3 - shift:] = 0
        mask[2 % bsz, seq - 4 - shift:] = 0
    elif kind == "gap":
        mask[1, seq // 4 + shift: seq // 2] = 0
        mask[0, 3: 6 + shift] = 0
    elif kind == "empty":
        mask[1] = 0
        mask[0, :4 + shift] = 0
    return mask


def _flex_fallback_check(asink, kind, window, device, dtype, tol, **kw):
    torch.manual_seed(0)
    bsz, heads, kv, seq, dim = 3, 4, 2, 40 if device == "cpu" else 300, 16 if device == "cpu" else 64
    grads = device != "cpu"  # FlexAttention has no CPU backward
    attn = types.SimpleNamespace(
        sinks = torch.randn(heads, device = device, requires_grad = grads), scaling = dim ** -0.5,
        sliding_window = window, training = True, num_key_value_groups = heads // kv,
    )
    q = torch.randn(bsz, heads, seq, dim, device = device)
    k = torch.randn(bsz, kv, seq, dim, device = device)
    v = torch.randn(bsz, kv, seq, dim, device = device)
    xs = [t.to(dtype).requires_grad_(grads) for t in (q, k, v)]
    mask = _mask_case(kind, bsz, seq, device)
    got = asink.flex_attention_with_sink(attn, *xs, attention_mask = mask, **kw)
    leaves = [t.detach().double().requires_grad_(grads) for t in (q, k, v, attn.sinks)]
    want = _sink_oracle(*leaves, attn.scaling, window, mask)
    err = (got.double() - want).abs().max().item()
    assert err < tol, (kind, window, err)
    if grads:
        grad = torch.randn_like(want)
        got.backward(grad.to(got.dtype))
        want.backward(grad)
        for a, b in zip(xs + [attn.sinks], leaves):
            err = (a.grad.double() - b.grad).abs().max().item() / b.grad.abs().max().item()
            assert err < 3e-2, (kind, window, err)


@pytest.mark.parametrize("window", [None, 8])
@pytest.mark.parametrize("kind", ["left", "right", "gap", "empty"])
def test_flex_fallback_honours_the_mask(monkeypatch, kind, window):
    # The fallback once kept only the first valid index (left padding): right padding, gaps and empty rows went wrong.
    asink = _flex_modules_on_cpu(monkeypatch)
    with torch.no_grad():
        _flex_fallback_check(asink, kind, window, "cpu", torch.float32, 1e-4, compile = False)


@pytest.mark.parametrize("window", [None, 8])
def test_valid_token_masks_stay_in_bounds_past_the_sequence(monkeypatch, window):
    # torch 2.5 builds block masks at block-rounded q / kv positions; an unpadded valid mask raised IndexError there.
    utils = _flex_modules_on_cpu(monkeypatch)
    from torch.nn.attention.flex_attention import _DEFAULT_SPARSE_BLOCK_SIZE as block

    length = 100
    valid = torch.ones(2, length, dtype = torch.bool)
    valid[1, :30] = False
    mask_mod = (
        utils.generate_causal_mask_with_valid_tokens(valid) if window is None
        else utils.generate_sliding_window_mask_with_valid_tokens(window, valid)
    )
    last = -(-length // block) * block - 1
    b, h = torch.tensor(1), torch.tensor(0)
    assert not mask_mod(b, h, torch.tensor(last), torch.tensor(last)).item()
    assert not mask_mod(b, h, torch.tensor(last), torch.tensor(length - 1)).item()
    assert mask_mod(b, h, torch.tensor(length - 1), torch.tensor(length - 1)).item()
    assert not mask_mod(b, h, torch.tensor(length - 1), torch.tensor(0)).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("window", [None, 128])
@pytest.mark.parametrize("kind", ["left", "right", "gap", "empty"])
def test_flex_fallback_honours_the_mask_cuda(kind, window):
    from unsloth_zoo.flex_attention import attention_sink as asink

    if asink.flex_attention_with_sink is None:
        pytest.skip("needs FlexAttention")
    _flex_fallback_check(asink, kind, window, "cuda", torch.bfloat16, 3e-2)


@pytest.mark.parametrize("padded", [False, True])
def test_tensor_mask_compiled_backward_through_dispatcher(monkeypatch, padded):
    # An enclosing torch.compile keeps the flash route for tensor masks (layout read eagerly at one graph break).
    fs = _fs()
    from torch._dynamo.utils import counters

    monkeypatch.setattr(fs, "_VARLEN_LSE_PACKED", True)
    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)
    monkeypatch.setattr(fs, "flash_attention_with_sink", lambda q, k, v, sinks, **kw: q * 2)
    attn = _attn_stub()

    def step(q, mask):
        out = fs.flash_attention_with_sink_or_none(attn, q, q, q, mask)
        return out.float().square().mean()

    torch._dynamo.reset()
    counters.clear()
    compiled = torch.compile(step, backend = "aot_eager", dynamic = True)
    graphs = []
    for length in (16, 24, 32, 24):
        q = torch.randn(2, 4, length, 64, requires_grad = True)
        mask = _padded_mask(length) if padded else torch.ones(2, length, dtype = torch.long)
        compiled(q, mask).backward()
        q2 = q.detach().requires_grad_()
        step(q2, mask).backward()
        torch.testing.assert_close(q.grad, q2.grad)
        graphs.append(counters["stats"]["unique_graphs"])
    # dynamic shapes: no recompiles after the first length
    assert graphs[0] == graphs[-1], graphs


def test_gpt_oss_training_tries_flash_before_flex():
    from unsloth_zoo.temporary_patches import gpt_oss

    src = inspect.getsource(gpt_oss.patch_GptOssAttention)
    branch = src[src.index("if self.training:"):]
    assert branch.index("flash_attention_with_sink_or_none(") < branch.index("flex_attention_with_sink(")


class _Attn(torch.nn.Module):
    def __init__(self, heads, groups, window):
        super().__init__()
        self.sinks = torch.nn.Parameter(torch.randn(heads, device = "cuda"))
        self.scaling = 64 ** -0.5
        self.sliding_window = window
        self.num_key_value_groups = groups


def _reference(q, k, v, sinks, scale, window, valid):
    heads, seq = q.shape[1], q.shape[2]
    k = k.repeat_interleave(heads // k.shape[1], 1)
    v = v.repeat_interleave(heads // v.shape[1], 1)
    logits = (q @ k.transpose(-1, -2)) * scale
    i = torch.arange(seq, device = q.device)
    keep = i[:, None] >= i[None, :]
    if window:
        keep = keep & (i[:, None] - i[None, :] < window)
    keep = keep[None, None] & valid[:, None, None, :]
    logits = logits.masked_fill(~keep, float("-inf"))
    sink = sinks.view(1, -1, 1, 1).expand(q.shape[0], -1, seq, 1)
    p = torch.softmax(torch.cat([logits, sink], -1), -1)[..., :-1]
    return (p @ v).transpose(1, 2)


@pytest.mark.skipif(not _cuda_sm8x(), reason = "torch's flash kernel needs CUDA sm80+")
@pytest.mark.parametrize("window", [None, 48])
@pytest.mark.parametrize("pad", [None, "left", "right"])
def test_matches_fp64_reference(window, pad, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "1")
    fs = _fs()
    torch.manual_seed(0)
    bsz, heads, kv, seq = 3, 8, 2, 200
    attn = _Attn(heads, heads // kv, window)
    q = torch.randn(bsz, heads, seq, 64, device = "cuda") * 1.5
    k = torch.randn(bsz, kv, seq, 64, device = "cuda") * 1.5
    v = torch.randn(bsz, kv, seq, 64, device = "cuda")
    grad = torch.randn(bsz, seq, heads, 64, device = "cuda")
    mask = torch.ones(bsz, seq, dtype = torch.long, device = "cuda")
    if pad == "left":
        mask[1, :37] = 0; mask[2, :90] = 0
    elif pad == "right":
        mask[1, seq - 53:] = 0; mask[2, seq - 7:] = 0
    valid = mask.bool()
    leaves = [t.double().requires_grad_() for t in (q, k, v, attn.sinks.detach())]
    want = _reference(*leaves, attn.scaling, window, valid)
    (want * grad.double() * valid[:, :, None, None]).sum().backward()

    xs = [t.to(torch.bfloat16).requires_grad_() for t in (q, k, v)]
    before = dict(fs.FLASH_SINK_STATS)
    got = fs.flash_attention_with_sink_or_none(attn, *xs, mask if pad else None)
    if pad and not fs._VARLEN_LSE_PACKED:
        assert got is None
        return
    assert got is not None
    assert fs.FLASH_SINK_STATS["varlen" if pad else "dense"] == before["varlen" if pad else "dense"] + 1
    (got.float() * grad * valid[:, :, None, None]).sum().backward()

    def close(a, b, sel = None):
        a, b = a.float(), b.float()
        if sel is not None:
            a, b = a[sel], b[sel]
        err = (a - b).abs().max().item() / b.abs().max().item()
        assert err < 2e-2, err

    close(got, want, valid)
    close(xs[0].grad.transpose(1, 2), leaves[0].grad.transpose(1, 2), valid)
    close(xs[1].grad, leaves[1].grad)
    close(xs[2].grad, leaves[2].grad)
    close(attn.sinks.grad, leaves[3].grad)


@pytest.mark.skipif(not _cuda_sm8x() or not _VARLEN_OK(), reason = "torch's flash kernel needs CUDA sm80+, varlen needs torch 2.7+")
def test_padding_mask_on_another_device(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "1")
    fs = _fs()
    attn = _Attn(8, 4, None)
    q = torch.randn(2, 8, 64, 64, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    k = torch.randn(2, 2, 64, 64, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    v = torch.randn_like(k).requires_grad_()
    mask = torch.ones(2, 64, dtype = torch.long)
    mask[1, :20] = 0
    got = fs.flash_attention_with_sink_or_none(attn, q, k, v, mask)
    want = fs.flash_attention_with_sink_or_none(attn, q, k, v, mask.cuda())
    assert got is not None and got.device == q.device
    torch.testing.assert_close(got, want)
    got.float().sum().backward()


def _graph_check(packed):
    fs = _fs()
    heads, kv, d = 8, 2, 64
    sinks = torch.nn.Parameter(torch.randn(heads, device = "cuda"))
    if packed:
        q = torch.randn(96, heads, d, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        k = torch.randn(96, kv, d, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        cu = torch.tensor([0, 40, 96], dtype = torch.int32, device = "cuda")
        call = lambda q, k, v: fs.flash_attention_with_sink(q, k, v, sinks, scale = 0.125, cu_seqlens = cu, max_seqlen = 56)
    else:
        q = torch.randn(2, 48, heads, d, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        k = torch.randn(2, 48, kv, d, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        call = lambda q, k, v: fs.flash_attention_with_sink(q, k, v, sinks, scale = 0.125)
    v = torch.randn_like(k).requires_grad_()
    explained = torch._dynamo.explain(lambda q, k, v: call(q, k, v).float().sum())(q, k, v)
    assert explained.graph_count == 1 and explained.graph_break_count == 0, explained.break_reasons
    want = call(q, k, v)
    got = torch.compile(call, fullgraph = True)(q, k, v)
    torch.testing.assert_close(got.float(), want.float(), atol = 1e-2, rtol = 1e-2)


@pytest.mark.skipif(not _cuda_sm8x(), reason = "torch's flash kernel needs CUDA sm80+")
@pytest.mark.parametrize("packed", [False, True])
def test_one_graph_under_compile(packed):
    if packed and not _VARLEN_OK():
        pytest.skip("packed flash sink needs the torch 2.7+ varlen logsumexp layout")
    # fresh process: no prior compile or cache state
    import os, subprocess, sys

    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('t', {__file__!r}); "
        "t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t); "
        f"t._graph_check({packed})"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, env = dict(os.environ))
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]


def _capture_replay_check(compiled, kind):
    # The gpt-oss training branch, warmed on a side stream as torch.cuda.graph expects, captured, then replayed after
    # the mask and values change in place: the replay must read the new mask.
    from unsloth_zoo.flex_attention import flex_attention_with_sink

    fs = _fs()
    torch.manual_seed(0)
    bsz, heads, kv, seq, dim = 3, 8, 2, 256, 64
    attn = types.SimpleNamespace(
        sinks = torch.randn(heads, device = "cuda"), scaling = dim ** -0.5, sliding_window = None,
        training = True, num_key_value_groups = heads // kv,
    )

    def caller(q, k, v, mask):
        out = fs.flash_attention_with_sink_or_none(attn, q, k, v, mask)
        if out is None:
            out = flex_attention_with_sink(attn, q, k, v, attention_mask = mask)
        return out

    assert torch.cuda.current_stream() == torch.cuda.default_stream()
    fn = torch.compile(caller, dynamic = False) if compiled else caller
    q = torch.randn(bsz, heads, seq, dim, device = "cuda", dtype = torch.bfloat16)
    k = torch.randn(bsz, kv, seq, dim, device = "cuda", dtype = torch.bfloat16)
    v = torch.randn(bsz, kv, seq, dim, device = "cuda", dtype = torch.bfloat16)
    mask = _mask_case(kind, bsz, seq, "cuda")
    with torch.no_grad():
        eager_first = caller(q, k, v, mask)  # default stream: the packed flash route for left / right padding
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn(q, k, v, mask)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn(q, k, v, mask)
        graph.replay()
        torch.cuda.synchronize()
        valid = mask.bool()[:, :, None, None]
        torch.testing.assert_close((out * valid).float(), (eager_first * valid).float(), atol = 2e-2, rtol = 2e-2)
        mask.copy_(_mask_case(kind, bsz, seq, "cuda", shift = 17))
        v.copy_(torch.randn_like(v))
        graph.replay()
        torch.cuda.synchronize()
        want = _sink_oracle(q, k, v, attn.sinks, attn.scaling, None, mask)
        err = (out.double() - want).abs().max().item()
        assert err < 3e-2, (kind, compiled, err)
        eager = caller(q, k, v, mask)
        valid = mask.bool()[:, :, None, None]
        torch.testing.assert_close((out * valid).float(), (eager * valid).float(), atol = 2e-2, rtol = 2e-2)
    print("capture replay ok", kind, "compiled" if compiled else "eager", "max err %.2e" % err)


def _flex_ok():
    try:
        from unsloth_zoo.flex_attention import flex_attention_with_sink
    except Exception:
        return False
    return flex_attention_with_sink is not None


@pytest.mark.skipif(not _cuda_sm8x() or not _VARLEN_OK(), reason = "torch's flash kernel needs CUDA sm80+, varlen needs torch 2.7+")
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("kind", ["left", "right", "gap"])
def test_cuda_graph_capture_replays_a_changed_mask(compiled, kind):
    if not _flex_ok():
        pytest.skip("needs FlexAttention")
    # fresh process: the capture must not depend on flex having been compiled by an earlier test
    import os, subprocess, sys

    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('t', {__file__!r}); "
        "t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t); "
        f"t._capture_replay_check({compiled}, {kind!r})"
    )
    env = dict(os.environ, UNSLOTH_FLASH_SINK_ATTENTION = "1")
    out = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, env = env)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    print(out.stdout[-500:])


def _compiled_dispatch_check():
    fs = _fs()
    from torch._dynamo.utils import counters

    for padded in (False, True):
        if padded and not fs._VARLEN_LSE_PACKED:
            continue
        torch.manual_seed(0)
        attn = _Attn(8, 4, None)
        torch._dynamo.reset()
        counters.clear()
        step = lambda q, k, v, mask: fs.flash_attention_with_sink_or_none(attn, q, k, v, mask).float().square().mean()
        # No mask: one fullgraph graph. Padding mask: the layout is read eagerly at one graph break.
        compiled = torch.compile(step, fullgraph = not padded, dynamic = True)
        graphs = []
        for seq in (48, 80, 112, 144):
            q = torch.randn(2, 8, seq, 64, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
            k = torch.randn(2, 2, seq, 64, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
            v = torch.randn_like(k).requires_grad_()
            mask = None
            if padded:
                mask = torch.ones(2, seq, dtype = torch.long, device = "cuda")
                mask[1, :seq // 3] = 0
            # Compile (and Inductor's autotuning, which runs the ops too) happens on the first call of a length.
            compiled(q, k, v, mask).backward()
            graphs.append(counters["stats"]["unique_graphs"])
            for t in (q, k, v, attn.sinks):
                t.grad = None
            # Profile one compiled call alone: the eager reference below must not count towards engagement.
            with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU]) as prof:
                compiled(q, k, v, mask).backward()
            ops = {e.key: e.count for e in prof.key_averages() if "flash_attention" in e.key}
            assert ops.get("aten::_flash_attention_forward", 0) == 1, (seq, ops)
            assert ops.get("aten::_flash_attention_backward", 0) == 1, (seq, ops)
            got = [t.grad.clone() for t in (q, k, v)] + [attn.sinks.grad.clone()]
            for t in (q, k, v, attn.sinks):
                t.grad = None
            step(q, k, v, mask).backward()
            want = [t.grad for t in (q, k, v)] + [attn.sinks.grad]
            attn.sinks.grad = None
            for a, b in zip(got, want):
                torch.testing.assert_close(a.float(), b.float(), atol = 2e-2, rtol = 2e-2)
        print("compiled dispatch padded=%s:" % padded, graphs, dict(counters["graph_break"]))
        # The second length may recompile once (Dynamo makes the length dynamic there); none after it.
        assert graphs[1:] == [graphs[1]] * (len(graphs) - 1), graphs
        if padded:
            assert all("disable" in reason for reason in counters["graph_break"]), dict(counters["graph_break"])
        else:
            assert sum(counters["graph_break"].values()) == 0, dict(counters["graph_break"])


@pytest.mark.skipif(not _cuda_sm8x(), reason = "torch's flash kernel needs CUDA sm80+")
def test_compiled_backward_through_dispatcher():
    import os, subprocess, sys

    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('t', {__file__!r}); "
        "t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t); "
        "t._compiled_dispatch_check()"
    )
    # Forced on: the auto policy leaves sm90 / sm100 on flex.
    env = dict(os.environ, UNSLOTH_FLASH_SINK_ATTENTION = "1")
    out = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, env = env)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]


def _inference_mask(length):
    with torch.inference_mode():
        mask = torch.ones(2, length, dtype = torch.bool)
        mask[1, :10] = False
    return mask


@pytest.mark.parametrize("length", [255, 256])
def test_inference_mode_mask_trains_through_flex(monkeypatch, length):
    # A bool mask made under inference_mode, reused with gradients: at whole-block lengths the padded copy used to be
    # the mask itself, and FlexAttention cannot save an inference tensor for backward.
    asink = _flex_modules_on_cpu(monkeypatch)
    import torch.nn.attention.flex_attention as tflex

    # FlexAttention has no CPU backward; skip only its device check so the forward-time autograd save still runs.
    monkeypatch.setattr(tflex, "_validate_device", lambda *a, **k: None, raising = False)
    attn = types.SimpleNamespace(sinks = torch.zeros(2), scaling = 0.125, sliding_window = 128, training = True,
                                 num_key_value_groups = 1)
    q, k, v = (torch.randn(2, 2, length, 64, requires_grad = True) for _ in range(3))
    out = asink.flex_attention_with_sink(attn, q, k, v, attention_mask = _inference_mask(length), compile = False)
    assert out.shape == (2, length, 2, 64) and out.requires_grad


@pytest.mark.parametrize("window", [None, 128])
def test_valid_token_mask_one_graph_across_block_alignment(monkeypatch, window):
    # The block padding must not branch on the length: dynamic shapes keep one graph at and off 128 alignment.
    utils = _flex_modules_on_cpu(monkeypatch)
    from torch._dynamo.utils import counters

    def predicate(mask):
        valid = mask.to(torch.bool)
        mask_mod = (
            utils.generate_causal_mask_with_valid_tokens(valid) if window is None
            else utils.generate_sliding_window_mask_with_valid_tokens(window, valid)
        )
        b, q = torch.tensor([0, 1, 1]), torch.tensor([0, 9, 10])
        return mask_mod(b, torch.zeros_like(b), q, q)

    torch._dynamo.reset()
    counters.clear()
    fn = torch.compile(predicate, backend = "eager", dynamic = True, fullgraph = True)
    for length in (255, 256, 257, 384, 385):
        mask = torch.ones(2, length, dtype = torch.long)
        mask[1, :10] = 0
        assert fn(mask).tolist() == [True, False, True]
    assert counters["stats"]["unique_graphs"] == 1


class _FakeCudaDevices:
    """CPU stand-in for the current-device state: torch.cuda.device switches it, and only the streams of the
    devices in `capturing` are capturing."""

    def __init__(self, monkeypatch, current = 0, capturing = ()):
        import contextlib

        self.current = current
        self.capturing = set(capturing)
        self.entered = []
        self.streams = {}   # device index -> its current stream; "default" unless set

        @contextlib.contextmanager
        def device(d):
            index = d.index if isinstance(d, torch.device) else int(d)
            self.entered.append(index)
            previous, self.current = self.current, index
            try:
                yield
            finally:
                self.current = previous

        monkeypatch.setattr(torch.cuda, "device", device)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.current)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: self.current in self.capturing)

        def current_stream(d = None):
            index = self.current if d is None else (d.index if isinstance(d, torch.device) else int(d))
            return (index, self.streams.get(index, "default"))

        monkeypatch.setattr(torch.cuda, "current_stream", current_stream)


def test_host_mask_declines_inside_cuda_graph_capture(monkeypatch):
    # A host-to-device copy cannot be captured: say so, and name the fix, instead of a CUDA capture error.
    asink = _flex_modules_on_cpu(monkeypatch)
    check = asink._mask_for_capture
    mask = torch.ones(2, 8, dtype = torch.long)
    cuda = _FakeCudaDevices(monkeypatch)
    check(mask, torch.device("cuda", 0))
    cuda.capturing = {0}
    check(mask, torch.device("cpu"))
    with pytest.raises(RuntimeError, match = "move the mask to cuda:0"):
        check(mask, torch.device("cuda", 0))


def test_host_mask_check_reads_the_query_device_stream(monkeypatch):
    # Capture on cuda:1 while cuda:0 is current: the query device's stream decides, not the current device's.
    asink = _flex_modules_on_cpu(monkeypatch)
    check = asink._mask_for_capture
    cuda = _FakeCudaDevices(monkeypatch, current = 0, capturing = {1})
    with pytest.raises(RuntimeError, match = "move the mask to cuda:1"):
        check(torch.ones(2, 8, dtype = torch.long), torch.device("cuda", 1))
    assert cuda.current == 0


class _PeerMask:
    def __init__(self, index, streams):
        self.device = torch.device("cuda", index)
        self.streams, self.copies = streams, []

        self.contiguous = True
        self.layout = torch.strided

    def is_contiguous(self):
        return self.contiguous

    def to(self, device):
        self.copies.append(self.streams[self.device.index])
        return types.SimpleNamespace(device = device)


def test_peer_cuda_mask_capture_copies_off_the_default_stream(monkeypatch):
    import contextlib
    asink = _flex_modules_on_cpu(monkeypatch)
    check = asink._mask_for_capture
    cuda = _FakeCudaDevices(monkeypatch, current = 0)
    streams = {1: "default"}

    @contextlib.contextmanager
    def use(stream):
        previous, streams[1] = streams[1], stream
        try:
            yield
        finally:
            streams[1] = previous

    monkeypatch.setattr(torch.cuda, "current_stream", lambda d = None: (d.index, streams[d.index]))
    monkeypatch.setattr(torch.cuda, "default_stream", lambda d = None: (d.index, "default"))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device = None: "side")
    monkeypatch.setattr(torch.cuda, "stream", use)
    monkeypatch.setattr(asink, "_PEER_COPY_STREAMS", {})
    peer_access = {(1, 0)}   # (source, query) as torch's copy checks it
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda d, p: (d, p) in peer_access)
    peer = _PeerMask(1, streams)
    assert check(peer, torch.device("cuda", 0)) is peer and peer.copies == []
    cuda.capturing = {0}
    assert check(peer, torch.device("cuda", 0)).device == torch.device("cuda", 0)
    assert peer.copies == ["side"] and streams[1] == "default"
    streams[1] = "user"
    check(peer, torch.device("cuda", 0))
    assert peer.copies == ["side", "user"] and cuda.current == 0


def test_peer_mask_capture_refuses_copies_it_cannot_hold(monkeypatch):
    # Inside a capture a peer copy must run between the two streams' barriers. Without peer access the copy is staged
    # through the host, and a strided mask is first made contiguous on the source GPU before its stream joins the
    # capture, so the replay would copy a stale temporary: refused with the fix. With peer access a strided mask is
    # one direct copy kernel and is copied; a non-strided layout always needs the temporary.
    asink = _flex_modules_on_cpu(monkeypatch)
    check = asink._mask_for_capture
    cuda = _FakeCudaDevices(monkeypatch, current = 0)
    streams = {1: "user"}
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d = None: (d.index, streams[d.index]))
    monkeypatch.setattr(torch.cuda, "default_stream", lambda d = None: (d.index, "default"))
    peer_access = {(1, 0)}   # (source, query) as torch's copy checks it
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda d, p: (d, p) in peer_access)
    peer = _PeerMask(1, streams)
    peer.contiguous = False
    assert check(peer, torch.device("cuda", 0)) is peer   # not capturing: unchanged, the eager copy handles strides
    cuda.capturing = {0}
    assert check(peer, torch.device("cuda", 0)).device == torch.device("cuda", 0)
    assert peer.copies == ["user"]
    peer.layout = torch.sparse_coo
    with pytest.raises(RuntimeError, match = "move the mask to cuda:0"):
        check(peer, torch.device("cuda", 0))
    peer.layout = torch.strided
    for contiguous in (True, False):
        peer.contiguous = contiguous
        peer_access.clear()
        with pytest.raises(RuntimeError, match = "move the mask to cuda:0"):
            check(peer, torch.device("cuda", 0))
    assert peer.copies == ["user"]


def test_traced_caller_still_refuses_a_mask_the_capture_cannot_copy(monkeypatch):
    # A traced caller cannot decide at trace time whether a capture is running: the check runs at call time inside
    # an opaque op, with no graph break, and refuses the host mask as an eager caller does.
    asink = _flex_modules_on_cpu(monkeypatch)
    if asink._PEER_MASK_TO_DEVICE is None:
        pytest.skip("torch.library.custom_op unavailable")
    cuda = _FakeCudaDevices(monkeypatch, current = 0)
    copied = []
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: copied.append(a) or self.clone(), raising = False)

    def step(mask):
        return asink._mask_to_query_device(mask, torch.device("cuda", 0)).sum()

    torch._dynamo.reset()
    fn = torch.compile(step, backend = "eager", fullgraph = True)
    mask = torch.ones(2, 8, dtype = torch.long)
    try:
        assert fn(mask).item() == 16 and copied == [(torch.device("cuda", 0),)]
        cuda.capturing = {0}
        with pytest.raises(RuntimeError, match = "move the mask to cuda:0"):
            fn(mask)
    finally:
        torch._dynamo.reset()


_NO_CUDA_LINKED = "not linked with support for cuda"


def _fake_cuda_index_unsupported():
    """The reason a torch build cannot trace a tensor-indexed read of a fake cuda tensor, or None when it can.

    A CPU-only torch build (the Core CI runners) raises "PyTorch is not linked with support for cuda devices" from
    `aten.index` on a FakeTensor placed on cuda, while gather / index_select on the same tensors work. Only that
    exact error is treated as "unsupported"; anything else propagates so a real tracing failure is never skipped."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    try:
        with FakeTensorMode():
            rows = torch.arange(2, device = "cuda:0")
            torch.zeros(2, dtype = torch.long, device = "cuda:0")[rows]
    except RuntimeError as error:
        if _NO_CUDA_LINKED in str(error):
            return str(error)
        raise
    return None


def test_fake_cuda_index_probe_only_fails_on_a_cpu_only_build():
    # The traced padding-mask test skips on the probe: a CUDA-linked build must never take that skip.
    reason = _fake_cuda_index_unsupported()
    if torch.backends.cuda.is_built():
        assert reason is None, reason
    else:
        assert reason is not None and _NO_CUDA_LINKED in reason


def test_off_device_padding_mask_moves_only_its_indices_when_traced(monkeypatch):
    from unittest.mock import patch
    from torch._subclasses.fake_tensor import FakeTensorMode

    asink = _flex_modules_on_cpu(monkeypatch)
    if getattr(asink, "_PEER_MASK_TO_DEVICE", None) is None:
        pytest.skip("torch.library.custom_op unavailable")
    unsupported = _fake_cuda_index_unsupported()
    if unsupported is not None:
        pytest.skip(f"this torch build cannot index a fake cuda tensor: {unsupported}")
    asink.compiled_create_block_mask = lambda mask_mod, bsz, *a, **k: mask_mod(*(torch.arange(bsz, device = k["device"]),) * 4)
    asink.uncompiled_flex_attention = lambda q, k, v, *, block_mask, **kw: (q * block_mask[:, None, None, None], q[..., 0])
    asink.flex_output_and_lse = lambda result: result
    moved = []

    def backend(gm, inputs):
        for node in gm.graph.nodes:
            val = node.meta.get("example_value", node.meta.get("val"))
            ins = [a.meta.get("example_value") for a in node.all_input_nodes]
            if isinstance(val, torch.Tensor) and val.device.type == "cuda" and \
                    any(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in ins):
                moved.append(tuple(val.shape))
        return gm.forward

    def step(q, k, mask, module):
        return asink.flex_attention_with_sink(module, q, k, k, attention_mask = mask, compile = False)

    with FakeTensorMode():
        cuda = torch.device("cuda", 0)
        q = torch.empty(2, 2, 256, 64, device = cuda)
        k = torch.empty(2, 2, 384, 64, device = cuda)
        mask = torch.ones(2, 384, dtype = torch.long)
        module = types.SimpleNamespace(sinks = torch.zeros(2, device = cuda), training = True)
        with patch.object(torch.cuda, "is_available", return_value = False):
            torch._dynamo.reset()
            try:
                out = torch.compile(step, backend = backend, fullgraph = True)(q, k, mask, module)
            finally:
                torch._dynamo.reset()
        assert out[0].device == cuda
    assert moved == [(2,)], moved


def test_off_device_padding_mask_moves_only_its_indices(monkeypatch):
    # The eager half needs no fake-tensor indexing, so it runs on every build, CPU-only included.
    asink = _flex_modules_on_cpu(monkeypatch)
    if getattr(asink, "_PEER_MASK_TO_DEVICE", None) is None:
        pytest.skip("torch.library.custom_op unavailable")
    cuda = torch.device("cuda", 0)
    fake = _FakeCudaDevices(monkeypatch, current = 0)
    copies = []
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: copies.append((tuple(self.shape), a, k)) or
                        (self.clone() if not (a and a[0] is torch.int64) else self.long()), raising = False)
    mask = torch.ones(2, 384, dtype = torch.long)
    mask[1, :100] = 0
    got = asink._padding_start_on_device(mask, cuda)
    assert got.tolist() == [0, 100]
    assert [c[0] for c in copies if c[1] and isinstance(c[1][0], torch.device)] == [(2,)]
    copies.clear()
    fake.capturing = {0}
    with pytest.raises(RuntimeError, match = "move the mask to cuda:0"):
        asink._padding_start_on_device(mask, cuda)


def _pinning_build(monkeypatch):
    asink = _flex_modules_on_cpu(monkeypatch)
    build = asink.reused_compiled_create_block_mask
    utils = types.SimpleNamespace(**build.__globals__)  # the copy of utils this asink imported from
    monkeypatch.setitem(build.__globals__, "compiled_create_block_mask", lambda *a, **k: object())
    monkeypatch.delenv("UNSLOTH_FLEX_MASK_REUSE", raising = False)
    return build, utils, build.__globals__["_CAPTURED_BLOCK_MASKS"]


def _pinned(pins):
    return list(pins.values()) if isinstance(pins, dict) else list(pins)


def test_captured_block_mask_outlives_cache_eviction(monkeypatch):
    # The shape cache frees old shapes; a CUDA graph that captured one still replays its buffers, so it is kept.
    build, utils, pins = _pinning_build(monkeypatch)
    dev = torch.device("cuda", 0)
    cuda = _FakeCudaDevices(monkeypatch)
    warm = build(utils.causal_mask, None, None, 128, 128, device = dev)
    cuda.capturing = {0}
    captured = build(utils.causal_mask, None, None, 128, 128, device = dev)
    assert captured is warm
    assert build(utils.causal_mask, None, None, 128, 128, device = dev) is captured
    cuda.capturing = set()
    other = build(utils.causal_mask, None, None, 256, 256, device = dev)
    assert all(m is not captured for m in utils._BLOCK_MASK_CACHE.values())
    pinned = _pinned(pins)
    assert sum(m is captured for m in pinned) == 1 and all(m is not other for m in pinned)


class _FakeGraph:
    """Stands in for the CUDAGraph being captured (weak referenceable, like torch.cuda.CUDAGraph)."""

    def __init__(self):
        self.callbacks = []
        self.synchronized = False

    def register_destroy_callback(self, cb, *, synchronize_before_release = False):
        self.synchronized |= synchronize_before_release
        self.callbacks.append(cb)

    def reset(self):   # torch fires the cycle's destroy callbacks on reset; the graph may then be captured again
        callbacks, self.callbacks = self.callbacks, []
        for cb in callbacks:
            cb()


class _FakeMask:
    pass


def test_cold_capture_masks_are_shared_in_the_capture_and_die_with_its_graph(monkeypatch):
    # A capture that misses the cache builds the mask inside the graph: one per key for that graph, not one per call,
    # and freed with the graph, so repeated cold captures do not accumulate masks.
    import gc
    import weakref
    build, utils, pins = _pinning_build(monkeypatch)
    builds = [0]

    def builder(*a, **k):
        builds[0] += 1
        return _FakeMask()

    monkeypatch.setitem(build.__globals__, "compiled_create_block_mask", builder)
    built = build.__globals__["_CAPTURE_BUILT_BLOCK_MASKS"]
    dev = torch.device("cuda", 0)
    cuda = _FakeCudaDevices(monkeypatch)
    alive = []
    for cycle in range(20):
        utils.clear_block_mask_cache()
        # The graph lives in a dict the patched lookup reads, so clearing it drops the last reference (a
        # closure over a `del`eted local is F821 to ruff).
        current = {"graph": _FakeGraph()}
        monkeypatch.setitem(build.__globals__, "_capturing_graph", lambda: current["graph"])
        cuda.capturing = {0}
        masks = [build(utils.causal_mask, None, None, 256, 256, device = dev) for _ in range(4)]
        cuda.capturing = set()
        assert all(m is masks[0] for m in masks) and builds[0] == cycle + 1
        alive.append(weakref.ref(masks[0]))
        del masks
        current.clear()
        gc.collect()
    assert len(built) == 0 and all(r() is None for r in alive) and len(_pinned(pins)) == 0


def test_warm_captured_mask_is_unpinned_when_its_last_graph_retires(monkeypatch):
    import gc
    import weakref
    build, utils, pins = _pinning_build(monkeypatch)
    monkeypatch.setitem(build.__globals__, "compiled_create_block_mask", lambda *a, **k: _FakeMask())
    dev = torch.device("cuda", 0)
    cuda = _FakeCudaDevices(monkeypatch)
    warm = build(utils.causal_mask, None, None, 128, 128, device = dev)
    graphs = [_FakeGraph(), _FakeGraph()]
    for graph in graphs:
        monkeypatch.setitem(build.__globals__, "_capturing_graph", lambda graph = graph: graph)
        cuda.capturing = {0}
        assert build(utils.causal_mask, None, None, 128, 128, device = dev) is warm
        assert build(utils.causal_mask, None, None, 128, 128, device = dev) is warm
        cuda.capturing = set()
    assert all(graph.synchronized for graph in graphs)
    build(utils.causal_mask, None, None, 256, 256, device = dev)
    graphs[0].reset()
    assert sum(m is warm for m in _pinned(pins)) == 1
    cuda.capturing = {0}
    monkeypatch.setitem(build.__globals__, "_capturing_graph", lambda: graphs[0])
    assert build(utils.causal_mask, None, None, 128, 128, device = dev) is warm
    cuda.capturing = set()
    graphs[1].reset()
    assert sum(m is warm for m in _pinned(pins)) == 1
    graphs[0].reset()
    assert _pinned(pins) == []
    ref = weakref.ref(warm)
    del warm
    utils.clear_block_mask_cache()
    gc.collect()
    assert ref() is None

    class _NoHook:
        pass

    kept = build(utils.causal_mask, None, None, 64, 64, device = dev)
    monkeypatch.setitem(build.__globals__, "_capturing_graph", lambda: _NoHook())
    cuda.capturing = {0}
    assert build(utils.causal_mask, None, None, 64, 64, device = dev) is kept
    cuda.capturing = set()
    gc.collect()
    assert _pinned(pins) == [kept]
    utils.clear_block_mask_cache(release_captured = True)
    assert _pinned(pins) == []


def test_recapture_after_reset_builds_a_fresh_mask(monkeypatch):
    # reset() lets the same graph be captured again; the earlier cycle's mask is written only by that cycle's replay,
    # so the new capture must build its own. A graph without a per-cycle release hook does not share at all.
    build, utils, pins = _pinning_build(monkeypatch)
    monkeypatch.setitem(build.__globals__, "compiled_create_block_mask", lambda *a, **k: _FakeMask())
    built = build.__globals__["_CAPTURE_BUILT_BLOCK_MASKS"]
    dev = torch.device("cuda", 0)
    _FakeCudaDevices(monkeypatch, capturing = {0})
    graph = _FakeGraph()
    monkeypatch.setitem(build.__globals__, "_capturing_graph", lambda: graph)
    first = build(utils.causal_mask, None, None, 256, 256, device = dev)
    assert build(utils.causal_mask, None, None, 256, 256, device = dev) is first
    graph.reset()
    assert graph not in built
    second = build(utils.causal_mask, None, None, 256, 256, device = dev)
    assert second is not first and build(utils.causal_mask, None, None, 256, 256, device = dev) is second
    graph.reset()

    class _NoHook:
        pass

    other = _NoHook()
    monkeypatch.setitem(build.__globals__, "_capturing_graph", lambda: other)
    a = build(utils.causal_mask, None, None, 256, 256, device = dev)
    assert build(utils.causal_mask, None, None, 256, 256, device = dev) is not a and len(built) == 0


def test_cold_capture_masks_are_not_shared_across_capturing_streams(monkeypatch):
    # Two streams in one capture: a stream forked before the other built the mask has no captured dependency on that
    # build, so its replay could read the mask before it is written. Each capturing stream builds its own; calls on one
    # stream still share theirs.
    build, utils, pins = _pinning_build(monkeypatch)
    monkeypatch.setitem(build.__globals__, "compiled_create_block_mask", lambda *a, **k: _FakeMask())
    dev = torch.device("cuda", 0)
    cuda = _FakeCudaDevices(monkeypatch, capturing = {0})
    graph = _FakeGraph()
    monkeypatch.setitem(build.__globals__, "_capturing_graph", lambda: graph)
    cuda.streams[0] = "origin"
    a = build(utils.causal_mask, None, None, 256, 256, device = dev)
    cuda.streams[0] = "side"
    b = build(utils.causal_mask, None, None, 256, 256, device = dev)
    assert b is not a and build(utils.causal_mask, None, None, 256, 256, device = dev) is b
    cuda.streams[0] = "origin"
    assert build(utils.causal_mask, None, None, 256, 256, device = dev) is a
    graph.reset()
    assert len(build.__globals__["_CAPTURE_BUILT_BLOCK_MASKS"]) == 0 and len(_pinned(pins)) == 0


def test_cold_capture_without_a_graph_handle_keeps_nothing(monkeypatch):
    # torch without CUDAGraph.get_currently_capturing_graph: each call builds its own mask, a graph temporary that
    # nothing outside the caller keeps alive.
    import gc
    import weakref
    build, utils, pins = _pinning_build(monkeypatch)
    monkeypatch.setitem(build.__globals__, "compiled_create_block_mask", lambda *a, **k: _FakeMask())
    monkeypatch.setitem(build.__globals__, "_capturing_graph", None)
    dev = torch.device("cuda", 0)
    _FakeCudaDevices(monkeypatch, capturing = {0})
    first = build(utils.causal_mask, None, None, 256, 256, device = dev)
    assert build(utils.causal_mask, None, None, 256, 256, device = dev) is not first
    ref = weakref.ref(first)
    del first
    gc.collect()
    assert ref() is None and len(_pinned(pins)) == 0


def test_mask_built_inside_a_capture_is_never_handed_out(monkeypatch):
    build, utils, pins = _pinning_build(monkeypatch)
    built = build.__globals__["_CAPTURE_BUILT_BLOCK_MASKS"]
    dev = torch.device("cuda", 0)
    cuda = _FakeCudaDevices(monkeypatch)
    A, B = (256, 256), (384, 384)
    build(utils.causal_mask, None, None, *A, device = dev)
    build(utils.causal_mask, None, None, *B, device = dev)
    cuda.capturing = {0}
    graph = _FakeGraph()
    monkeypatch.setitem(build.__globals__, "_capturing_graph", lambda: graph)
    recorded = build(utils.causal_mask, None, None, *A, device = dev)
    assert any(m is recorded for per_stream in built[graph].values() for m in per_stream.values())
    assert all(m is not recorded for m in _pinned(pins))
    assert all(m is not recorded for m in utils._BLOCK_MASK_CACHE.values())
    cuda.capturing = set()
    assert build(utils.causal_mask, None, None, *A, device = dev) is not recorded
    build(utils.causal_mask, None, None, *B, device = dev)
    eager = build(utils.causal_mask, None, None, *A, device = dev)
    assert eager is not recorded
    cuda.capturing = {0}
    assert build(utils.causal_mask, None, None, *A, device = dev) is eager
    utils.clear_block_mask_cache(release_captured = True)
    assert len(built) == 0 and len(_pinned(pins)) == 0


def test_capture_takes_the_pinned_mask_over_a_concurrent_build(monkeypatch):
    build, utils, pins = _pinning_build(monkeypatch)
    dev = torch.device("cuda", 0)
    cuda = _FakeCudaDevices(monkeypatch)
    first = build(utils.causal_mask, None, None, 128, 128, device = dev)
    cuda.capturing = {0}
    assert build(utils.causal_mask, None, None, 128, 128, device = dev) is first
    cuda.capturing = set()
    (key,) = list(utils._BLOCK_MASK_CACHE)
    utils._BLOCK_MASK_CACHE[key] = second = object()
    cuda.capturing = {0}
    assert build(utils.causal_mask, None, None, 128, 128, device = dev) is first
    assert _pinned(pins) == [first] and second is not first


def test_block_mask_pin_reads_the_mask_device_stream(monkeypatch):
    # A capture on cuda:1 while cuda:0 is current must still pin the cuda:1 mask.
    build, utils, pins = _pinning_build(monkeypatch)
    monkeypatch.setitem(build.__globals__, "_MULTI_GPU", True)
    cuda = _FakeCudaDevices(monkeypatch, current = 0)
    warm = build(utils.causal_mask, None, None, 128, 128, device = torch.device("cuda", 1))
    cuda.capturing = {1}
    captured = build(utils.causal_mask, None, None, 128, 128, device = torch.device("cuda", 1))
    assert captured is warm and any(m is captured for m in _pinned(pins))


def test_compiled_caller_pins_its_captured_mask(monkeypatch):
    # Under an enclosing torch.compile the cache lookup must still run (and pin) at call time: a raw CUDA graph
    # capturing the compiled caller replays the mask's buffers after the cache evicted it.
    build, utils, pins = _pinning_build(monkeypatch)
    dev = torch.device("cuda", 0)
    cuda = _FakeCudaDevices(monkeypatch)

    def step(x):
        mask = build(utils.causal_mask, None, None, 128, 128, device = dev)
        return x + 1 if mask is not None else x

    torch._dynamo.reset()
    fn = torch.compile(step, backend = "eager")
    for _ in range(2):
        fn(torch.zeros(1))
    assert len(_pinned(pins)) == 0
    cuda.capturing = {0}
    fn(torch.zeros(1))
    assert len(_pinned(pins)) == 1


def test_recaptured_shape_reuses_its_pinned_mask(monkeypatch):
    build, utils, pins = _pinning_build(monkeypatch)
    dev = torch.device("cuda", 0)
    cuda = _FakeCudaDevices(monkeypatch)
    first = None
    for cycle in range(40):
        cuda.capturing = set()
        warm = build(utils.causal_mask, None, None, 128, 128, device = dev)
        cuda.capturing = {0}
        mask = build(utils.causal_mask, None, None, 128, 128, device = dev)
        first = first or mask
        assert mask is first and warm is first
        cuda.capturing = set()
        build(utils.causal_mask, None, None, 256 + 128 * (cycle % 3), 256, device = dev)
        utils.clear_block_mask_cache()
    assert len(_pinned(pins)) == 1
    utils.clear_block_mask_cache(release_captured = True)
    assert len(_pinned(pins)) == 0


def test_mask_reuse_off_breaks_the_compiled_graph_no_more_than_reuse_on(monkeypatch):
    # The real builder cannot be traced: create_block_mask(_compile = True) warns, and Dynamo breaks on the warning.
    # With reuse off it must sit behind the same disabled lookup as reuse on, not be traced into.
    import warnings
    from torch._dynamo.utils import counters
    build, utils, pins = _pinning_build(monkeypatch)

    def builder(*a, **k):
        warnings.warn("_compile flag on create_block_mask is deprecated", DeprecationWarning)
        return None

    monkeypatch.setitem(build.__globals__, "compiled_create_block_mask", builder)
    _FakeCudaDevices(monkeypatch)

    def step(x):
        mask = build(utils.causal_mask, None, None, 128, 128, device = torch.device("cuda", 0))
        return x + 1 if mask is None else x

    graphs = {}
    for reuse in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_FLEX_MASK_REUSE", reuse)
        torch._dynamo.reset()
        counters.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert torch.compile(step, backend = "eager")(torch.zeros(2)).tolist() == [1.0, 1.0]
        # Same graph count and the same break (the disabled lookup), not a break inside the builder.
        graphs[reuse] = (counters["stats"]["unique_graphs"], sorted(counters["graph_break"]))
    assert graphs["0"] == graphs["1"], graphs


def _fake_sdpa_gate(monkeypatch, flash_on = {1}):
    # SDPA's flash gate as torch 2.4 runs it: it inspects the *current* device, not the operands'.
    cuda = _FakeCudaDevices(monkeypatch, current = 0)
    flips = []
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: torch.empty(0))
    monkeypatch.setattr(torch.backends.cuda, "SDPAParams", lambda *a: object(), raising = False)
    monkeypatch.setattr(torch.backends.cuda, "can_use_flash_attention",
                        lambda params, debug: cuda.current in flash_on, raising = False)
    monkeypatch.setattr(torch.backends.cuda, "enable_flash_sdp", lambda on: flips.append(on))
    return cuda, flips


def test_sdpa_flash_probe_runs_on_the_query_device(monkeypatch):
    # cuda:0 (say a T4) current, the query on cuda:1 (an L4): the probe must judge, and cache, cuda:1 itself.
    fs = _fs()
    monkeypatch.setattr(fs, "_FLASH_RUNS_ON", {})
    cuda, _ = _fake_sdpa_gate(monkeypatch, flash_on = {1})
    monkeypatch.setattr(torch.backends.cuda, "flash_sdp_enabled", lambda: True)
    assert fs._flash_runs_on(torch.device("cuda", 1)) is True
    assert fs._flash_runs_on(torch.device("cuda", 0)) is False
    assert fs._FLASH_RUNS_ON == {1: True, 0: False} and cuda.current == 0


def test_sdpa_flash_probe_keeps_the_flash_toggle(monkeypatch):
    # Flash SDPA on (the default): the probe must not toggle the process-wide flag; off: lifted and restored.
    fs = _fs()
    _, flips = _fake_sdpa_gate(monkeypatch, flash_on = {0})
    monkeypatch.setattr(torch.backends.cuda, "flash_sdp_enabled", lambda: True)
    assert fs._sdpa_flash_gate(torch.device("cuda", 0)) is True and flips == []
    monkeypatch.setattr(torch.backends.cuda, "flash_sdp_enabled", lambda: False)
    assert fs._sdpa_flash_gate(torch.device("cuda", 0)) is True and flips == [True, False]


def test_sdpa_flash_probe_out_of_memory_is_not_cached(monkeypatch):
    # A transient OOM declines this call only; the next call probes again.
    fs = _fs()
    monkeypatch.setattr(fs, "_FLASH_RUNS_ON", {})

    def oom(device):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(fs, "_sdpa_flash_gate", oom)
    assert fs._flash_runs_on(torch.device("cuda", 0)) is False and fs._FLASH_RUNS_ON == {}
    monkeypatch.setattr(fs, "_sdpa_flash_gate", lambda device: True)
    assert fs._flash_runs_on(torch.device("cuda", 0)) is True


def test_cached_flash_probe_stays_in_a_fullgraph_compile(monkeypatch):
    # torch < 2.5: once a device is probed, the gate's cached answer must trace, so fullgraph compiles keep working.
    fs = _fs()
    monkeypatch.setattr(fs, "_FLASH_RUNS_ON", {0: True})
    monkeypatch.setattr(fs, "_sdpa_flash_gate", lambda device: 1 / 0)

    def step(x):
        return x + 1 if fs._flash_runs_on(torch.device("cuda", 0)) else x

    torch._dynamo.reset()
    assert torch.compile(step, backend = "eager", fullgraph = True)(torch.zeros(2)).tolist() == [1.0, 1.0]
    asked = []
    monkeypatch.setattr(fs, "_FLASH_RUNS_ON", {})
    monkeypatch.setattr(fs, "_sdpa_flash_gate", lambda device: asked.append(device) or False)
    assert fs._flash_runs_on(torch.device("cuda", 1)) is False and fs._flash_runs_on(torch.device("cuda", 1)) is False
    assert asked == [torch.device("cuda", 1)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
def test_mask_built_inside_a_real_capture_is_not_read_before_replay():
    if not _flex_ok():
        pytest.skip("needs FlexAttention")
    from unsloth_zoo.flex_attention import utils
    dev = torch.device("cuda", torch.cuda.current_device())
    A, B = 1024, 2048
    build = lambda n: utils.reused_compiled_create_block_mask(utils.causal_mask, None, None, n, n, device = dev)
    fresh = utils.compiled_create_block_mask(utils.causal_mask, None, None, A, A, device = dev)
    side = torch.cuda.Stream(device = dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        build(A)
        build(B)
    torch.cuda.current_stream(dev).wait_stream(side)
    torch.cuda.synchronize()
    zeros = torch.zeros(64 << 20, dtype = torch.uint8, device = dev)
    del zeros
    try:
        graphs = []
        for _ in range(2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream = side):
                snap = build(A).kv_num_blocks.clone()
            graphs.append((graph, snap))
        graphs[1][0].replay()
        torch.cuda.synchronize()
        assert torch.equal(graphs[1][1], fresh.kv_num_blocks)
        for _ in range(2):
            assert torch.equal(build(A).kv_num_blocks, fresh.kv_num_blocks)
            build(B)
        graphs[0][0].replay()
        torch.cuda.synchronize()
        assert torch.equal(graphs[0][1], fresh.kv_num_blocks)
    finally:
        utils.clear_block_mask_cache(release_captured = True)


def test_real_recapture_after_reset_does_not_read_the_earlier_cycle_mask():
    # A capture that is never replayed (here: reset right away) leaves its cold-built mask unwritten. Captured again,
    # the graph must build and write its own mask, not read that one.
    if not _flex_ok():
        pytest.skip("needs FlexAttention")
    from unsloth_zoo.flex_attention import utils
    dev = torch.device("cuda", torch.cuda.current_device())
    A = 1536
    build = lambda: utils.reused_compiled_create_block_mask(utils.causal_mask, None, None, A, A, device = dev)
    fresh = utils.compiled_create_block_mask(utils.causal_mask, None, None, A, A, device = dev)
    side = torch.cuda.Stream(device = dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        build()
    torch.cuda.current_stream(dev).wait_stream(side)
    torch.cuda.synchronize()
    try:
        graph = torch.cuda.CUDAGraph()
        for cycle in range(2):
            utils.clear_block_mask_cache()
            with torch.cuda.graph(graph, stream = side):
                snap = build().kv_num_blocks.clone()
            if cycle == 0:
                graph.reset()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(snap, fresh.kv_num_blocks)
    finally:
        utils.clear_block_mask_cache(release_captured = True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
def test_real_capture_on_two_streams_orders_each_mask_after_its_build():
    # Stream B forks from A before A builds the mask. B must read a mask its own branch wrote, not A's: A's build has
    # no captured dependency for B, so B's replay could read it before it is written. The builder writes a value that
    # changes per replay, so a read ahead of the write shows up as the previous replay's value.
    graph_type = torch.cuda.CUDAGraph
    if not (hasattr(graph_type, "get_currently_capturing_graph") and hasattr(graph_type, "register_destroy_callback")):
        pytest.skip("needs torch 2.14 capture lifecycle hooks")
    if not _flex_ok():
        pytest.skip("needs FlexAttention")
    from unsloth_zoo.flex_attention import utils
    dev = torch.device("cuda", torch.cuda.current_device())
    origin, branch = torch.cuda.Stream(device = dev), torch.cuda.Stream(device = dev)
    value = torch.zeros(1 << 20, dtype = torch.int32, device = dev)
    builds = []

    def builder(*a, **k):
        builds.append(torch.cuda.current_stream(dev))
        return types.SimpleNamespace(kv_num_blocks = value.clone())

    lookup = lambda: utils.reused_compiled_create_block_mask(utils.causal_mask, None, None, 256, 256, device = dev)
    saved = utils.compiled_create_block_mask
    utils.clear_block_mask_cache()
    utils.compiled_create_block_mask = builder
    try:
        graph = graph_type()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream = origin):
            branch.wait_stream(origin)
            torch.cuda._sleep(50_000_000)
            a = lookup().kv_num_blocks.clone()
            with torch.cuda.stream(branch):
                b = lookup().kv_num_blocks.clone()
            origin.wait_stream(branch)
        assert len(builds) == 2
        for n in range(1, 9):
            value.fill_(n)
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()
            assert bool((a == n).all()) and bool((b == n).all()), (n, int(b[0]))
    finally:
        utils.compiled_create_block_mask = saved
        utils.clear_block_mask_cache(release_captured = True)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason = "needs 2 GPUs")
@pytest.mark.parametrize("layout", ["contiguous", "strided", "transposed"])
@pytest.mark.parametrize("source_stream", ["default", "side"])
def test_peer_mask_capture_on_a_real_second_gpu(layout, source_stream):
    # Regression: a source GPU on its legacy default stream once broke the capture (cudaErrorStreamCaptureImplicit).
    # Without peer access the capture refuses the mask with the fix instead; with it, a strided mask is a direct
    # copy kernel the replay repeats. Training branch only: a generation prefill cannot be captured at all
    # (FlexAttentionCache copies its offset from the host).
    training = True
    if not _flex_ok():
        pytest.skip("needs FlexAttention")
    import contextlib, types
    from unsloth_zoo.flex_attention import flex_attention_with_sink
    d0, d1 = torch.device("cuda", 0), torch.device("cuda", 1)
    B, S, H, D = 2, 256, 4, 64
    qkv = [torch.randn(B, H, S, D, device = d1, dtype = torch.float16) for _ in range(3)]
    q, k, v = (t.clone() for t in qkv)   # the graph's inputs; the generation branch pads them in place
    attn = types.SimpleNamespace(sinks = torch.zeros(H, device = d1, dtype = torch.float32), training = training,
                                 num_key_value_groups = 1, scaling = D ** -0.5, sliding_window = None)
    if layout == "strided":
        mask = torch.ones(B, 2 * S, dtype = torch.long, device = d0)[:, ::2]
    elif layout == "transposed":
        mask = torch.ones(S, B, dtype = torch.long, device = d0).T
    else:
        mask = torch.ones(B, S, dtype = torch.long, device = d0)
    assert mask.is_contiguous() == (layout == "contiguous")
    mask[1, :40] = 0

    def step(q, k, v):
        with torch.no_grad():
            return flex_attention_with_sink(attn, q, k, v, attention_mask = mask)

    refused = not torch.cuda.can_device_access_peer(0, 1)
    source = torch.cuda.stream(torch.cuda.Stream(device = d0)) if source_stream == "side" else contextlib.nullcontext()
    with torch.cuda.device(d1), source:
        side = torch.cuda.Stream(device = d1)
        side.wait_stream(torch.cuda.current_stream(d1))
        with torch.cuda.stream(side):
            for _ in range(2):
                step(q, k, v)
        torch.cuda.current_stream(d1).wait_stream(side)
        torch.cuda.synchronize(d0)
        torch.cuda.synchronize(d1)
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match = "move the mask to cuda:1") if refused else contextlib.nullcontext():
            with torch.cuda.graph(graph, stream = side):
                out = step(q, k, v)
        if refused:
            return
        mask[1, :40] = 1
        mask[1, :70] = 0
        torch.cuda.synchronize(d0)
        want = step(*(t.clone() for t in qkv))   # independent inputs: a stale padding index cannot match
        graph.replay()
        torch.cuda.synchronize(d0)
        torch.cuda.synchronize(d1)
    torch.testing.assert_close(out.float(), want.float(), atol = 0, rtol = 0)
