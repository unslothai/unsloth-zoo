# SPDX-License-Identifier: AGPL-3.0-only
import pytest
import torch
import torch.nn.functional as F

from unsloth_zoo.temporary_patches import muse_glimmer_banded_attention as mg

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
W = 16
S_ON = mg._MIN_SEQ_MULTIPLE_OF_WINDOW * W          # first length that engages
H, HKV, D = 4, 2, 8


def _reference_band(q, k, v, w, scaling, ng):
    B, Hq, S, d = q.shape
    Hkv = k.shape[1]
    if ng > 1:
        k = k[:, :, None].expand(B, Hkv, ng, S, d).reshape(B, Hq, S, d)
        v = v[:, :, None].expand(B, Hkv, ng, S, d).reshape(B, Hq, S, d)
    idx = torch.arange(S, device=q.device)
    allowed = (idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - w)
    mask = torch.zeros(S, S, device=q.device, dtype=q.dtype).masked_fill(
        ~allowed, float("-inf"))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None], scale=scaling)
    return out.transpose(1, 2).contiguous()


def _band_mask(S, w, device=DEVICE):
    idx = torch.arange(S, device=device)
    return ((idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - w))[None, None]


class MuseGlimmerTextAttention:
    is_causal = True
    training = False

    def __init__(self, w=W, ng=H // HKV, is_local_attention=True):
        self.sliding_window = w
        self.num_key_value_groups = ng
        self.is_local_attention = is_local_attention


class MuseGlimmerVisionAttention(MuseGlimmerTextAttention):
    """Vision tower class name: must never be routed."""


@pytest.fixture(autouse=True)
def _clean_router(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MUSE_GLIMMER_BANDED_SDPA", raising=False)
    monkeypatch.delenv("UNSLOTH_MUSE_GLIMMER_BANDED_FORCE", raising=False)
    mg._enabled.cache_clear()
    mg._force_banded.cache_clear()
    calls = []

    def fake_sdpa(module, q, k, v, mask, dropout=0.0, scaling=None, is_causal=None, **kw):
        calls.append({"module": module, "mask": mask, "is_causal": is_causal})
        return "DEFERRED", None

    prev = mg._ORIG_SDPA[0]
    mg._ORIG_SDPA[0] = fake_sdpa
    counters = (mg._ENGAGED[0], mg._BANDED_ENGAGED[0], mg._DEFERRED[0])
    yield calls
    mg._ORIG_SDPA[0] = prev
    mg._ENGAGED[0], mg._BANDED_ENGAGED[0], mg._DEFERRED[0] = counters
    mg._enabled.cache_clear()
    mg._force_banded.cache_clear()


def _qkv(S, dtype=torch.float32, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(1, H, S, D, generator=g).to(DEVICE, dtype)
    k = torch.randn(1, HKV, S, D, generator=g).to(DEVICE, dtype)
    v = torch.randn(1, HKV, S, D, generator=g).to(DEVICE, dtype)
    return q, k, v


def _route(module, S, mask=None, is_causal=None, q=None, k=None, v=None, **kw):
    if q is None:
        q, k, v = _qkv(S)
    return mg._sdpa_maybe_muse_glimmer_banded(
        module, q, k, v, mask, dropout=0.0, scaling=D ** -0.5, is_causal=is_causal, **kw)


def test_registered_in_temporary_patches():
    from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES
    assert mg.patch_muse_glimmer_banded_sliding_attention in TEMPORARY_PATCHES


@pytest.mark.parametrize("S", [W, 2 * W, 3 * W - 1])
def test_defers_below_three_windows(_clean_router, S):
    out, weights = _route(MuseGlimmerTextAttention(), S)
    assert out == "DEFERRED" and weights is None
    assert len(_clean_router) == 1


def test_defers_on_full_attention_layer(_clean_router):
    out, _ = _route(MuseGlimmerTextAttention(is_local_attention=False), S_ON)
    assert out == "DEFERRED"


def test_defers_on_vision_attention(_clean_router):
    out, _ = _route(MuseGlimmerVisionAttention(), S_ON)
    assert out == "DEFERRED"


def test_defers_on_foreign_module(_clean_router):
    class LlamaAttention:
        is_local_attention = True
        is_causal = True
        training = False
        sliding_window = W
        num_key_value_groups = H // HKV

    out, _ = _route(LlamaAttention(), S_ON)
    assert out == "DEFERRED"


def test_defers_on_decode_step(_clean_router):
    g = torch.Generator(device="cpu").manual_seed(0)
    q = torch.randn(1, H, 1, D, generator=g).to(DEVICE)
    k = torch.randn(1, HKV, S_ON, D, generator=g).to(DEVICE)
    v = torch.randn(1, HKV, S_ON, D, generator=g).to(DEVICE)
    out, _ = _route(MuseGlimmerTextAttention(), S_ON, q=q, k=k, v=v)
    assert out == "DEFERRED"


@pytest.mark.parametrize("local", [True, False])
@torch.no_grad()
def test_one_token_grouped_decode(_clean_router, monkeypatch, local):
    monkeypatch.setattr(mg, "_PACK_MASKED_DECODE", True, raising=False)
    module = MuseGlimmerTextAttention(ng=16, is_local_attention=local)
    gen = torch.Generator().manual_seed(349)
    q = torch.randn(2, 32, 1, 128, generator=gen)
    k, v = torch.randn(2, 2, 2, 137, 128, generator=gen).unbind()
    mask = torch.zeros(2, 1, 1, 137, dtype=torch.bool)
    mask[0, :, :, 7:104] = True
    mask[1, :, :, 12:102] = True
    scale = 0.083
    expected = F.scaled_dot_product_attention(
        q, k.repeat_interleave(16, 1), v.repeat_interleave(16, 1), attn_mask=mask, scale=scale,
    )
    call = mg._sdpa_maybe_muse_glimmer_banded
    out, _ = call(module, q, k, v, mask, scaling=scale)
    assert not _clean_router
    torch.testing.assert_close(out, expected.transpose(1, 2))
    for other in (None, mask.expand(-1, 32, -1, -1), mask.float()):
        assert call(module, q, k, v, other)[0] == "DEFERRED"
    assert call(module, q, k, v, mask, dropout=0.1)[0] == "DEFERRED"
    assert call(module, q, k, v, mask, position_bias=q)[0] == "DEFERRED"
    with torch.enable_grad():
        assert call(module, q, k, v, mask)[0] == "DEFERRED"
    module.training = True
    assert call(module, q, k, v, mask)[0] == "DEFERRED"
    module.training = False
    monkeypatch.setattr(mg, "_PACK_MASKED_DECODE", False)
    assert call(module, q, k, v, mask)[0] == "DEFERRED"


def test_defers_on_padded_mask(_clean_router):
    mask = _band_mask(S_ON, W).clone()
    mask[..., :, S_ON // 2] = False
    out, _ = _route(MuseGlimmerTextAttention(), S_ON, mask=mask)
    assert out == "DEFERRED"


def test_defers_on_per_head_mask(_clean_router):
    mask = _band_mask(S_ON, W).expand(1, H, S_ON, S_ON).clone()
    out, _ = _route(MuseGlimmerTextAttention(), S_ON, mask=mask)
    assert out == "DEFERRED"


def test_defers_on_bidirectional_call_without_mask(_clean_router):
    out, _ = _route(MuseGlimmerTextAttention(), S_ON, mask=None, is_causal=False)
    assert out == "DEFERRED"


def test_defers_when_training_dropout_is_active(_clean_router):
    module = MuseGlimmerTextAttention()
    module.training = True
    q, k, v = _qkv(S_ON)
    out, _ = mg._sdpa_maybe_muse_glimmer_banded(
        module, q, k, v, None, dropout=0.1, scaling=D ** -0.5, is_causal=None)
    assert out == "DEFERRED"


def test_env_off_defers_everywhere(_clean_router, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MUSE_GLIMMER_BANDED_SDPA", "0")
    mg._enabled.cache_clear()
    out, _ = _route(MuseGlimmerTextAttention(), S_ON)
    assert out == "DEFERRED"


@pytest.mark.parametrize("with_mask", [False, True])
def test_engages_and_matches_reference(_clean_router, with_mask):
    S = S_ON
    q, k, v = _qkv(S)
    mask = _band_mask(S, W) if with_mask else None
    before = mg._BANDED_ENGAGED[0]
    out, weights = _route(MuseGlimmerTextAttention(), S, mask=mask, q=q, k=k, v=v)
    assert not _clean_router, "router deferred instead of engaging"
    assert weights is None
    assert mg._BANDED_ENGAGED[0] == before + 1
    ref = _reference_band(q, k, v, W, D ** -0.5, H // HKV)
    assert out.shape == ref.shape
    rel = (out - ref).norm() / ref.norm().clamp_min(1e-9)
    assert rel < 1e-5, f"forward rel {rel:.2e}"


def test_backward_matches_reference(_clean_router):
    S = S_ON
    q, k, v = _qkv(S)
    q_r, k_r, v_r = (t.clone().requires_grad_(True) for t in (q, k, v))
    q_b, k_b, v_b = (t.clone().requires_grad_(True) for t in (q, k, v))
    ref = _reference_band(q_r, k_r, v_r, W, D ** -0.5, H // HKV)
    out, _ = _route(MuseGlimmerTextAttention(), S, q=q_b, k=k_b, v=v_b)
    g = torch.randn_like(ref)
    (ref * g).sum().backward()
    (out * g).sum().backward()
    for name, a, b in (("dq", q_r.grad, q_b.grad),
                       ("dk", k_r.grad, k_b.grad),
                       ("dv", v_r.grad, v_b.grad)):
        rel = (a - b).norm() / a.norm().clamp_min(1e-9)
        assert rel < 1e-5, f"{name} rel {rel:.2e}"


def test_banded_engages_when_sliding_window_comes_from_kwargs(_clean_router):
    module = MuseGlimmerTextAttention()
    module.sliding_window = None
    before = mg._BANDED_ENGAGED[0]
    _route(module, S_ON, sliding_window=W)
    assert mg._BANDED_ENGAGED[0] == before + 1


def _sdpa_registry():
    modeling_utils = pytest.importorskip("transformers.modeling_utils")
    return modeling_utils.ALL_ATTENTION_FUNCTIONS


def test_compiled_deferral_does_not_recompile(_clean_router):
    """A traced counter recompiled every call and raised CheckpointError under DDP (unsloth#14063)."""
    from torch._dynamo.testing import CompileCounter

    mg._ORIG_SDPA[0] = lambda module, q, k, v, mask, **kw: (q.transpose(1, 2) * 2, None)
    module = MuseGlimmerTextAttention()
    counter = CompileCounter()

    @torch.compile(backend=counter, dynamic=False)
    def layer(q, k, v):
        return mg._sdpa_maybe_muse_glimmer_banded(
            module, q, k, v, None, dropout=0.0, scaling=D ** -0.5)[0] + 1

    torch._dynamo.reset()
    q, k, v = _qkv(W)
    for _ in range(4):
        layer(q, k, v)
    torch._dynamo.reset()
    assert counter.frame_count == 1



def test_compiled_banded_path_does_not_recompile(_clean_router):
    from torch._dynamo.testing import CompileCounter

    module = MuseGlimmerTextAttention()
    q, k, v = _qkv(S_ON)
    _route(module, S_ON, q=q, k=k, v=v)  # eager call first, so the counter is already past 1
    assert not _clean_router, "router deferred instead of engaging"
    counter = CompileCounter()

    @torch.compile(backend=counter, dynamic=False)
    def layer(q, k, v):
        return mg._sdpa_maybe_muse_glimmer_banded(
            module, q, k, v, None, dropout=0.0, scaling=D ** -0.5)[0] + 1

    torch._dynamo.reset()
    for _ in range(4):
        layer(q, k, v)
    torch._dynamo.reset()
    assert counter.frame_count == 1

def test_patch_is_idempotent():
    """TEMPORARY_PATCHES runs three times per process; a repeat install must not stack."""
    registry = _sdpa_registry()
    original = registry["sdpa"]
    prev_box = mg._ORIG_SDPA[0]

    # Importing unsloth already patched sdpa, so install a known plain one.
    def plain_sdpa(module, q, k, v, mask, **kw):
        return "PLAIN", None

    try:
        registry["sdpa"], mg._ORIG_SDPA[0] = plain_sdpa, None
        mg.patch_muse_glimmer_banded_sliding_attention()
        installed = registry["sdpa"]
        assert installed is not plain_sdpa
        mg.patch_muse_glimmer_banded_sliding_attention()
        assert registry["sdpa"] is installed
        assert mg._ORIG_SDPA[0] is plain_sdpa
    finally:
        registry["sdpa"] = original
        mg._ORIG_SDPA[0] = prev_box


def test_patch_preserves_wrapped_router_sentinels():
    """gemma-4 reads its re-entry sentinel off the installed sdpa."""
    registry = _sdpa_registry()
    original = registry["sdpa"]
    prev_box = mg._ORIG_SDPA[0]
    prev_attrs = dict(vars(mg._sdpa_maybe_muse_glimmer_banded))

    def gemma4_like(module, q, k, v, mask, **kw):
        return "GEMMA4", None

    gemma4_like._unsloth_gemma4_flash = True
    try:
        registry["sdpa"], mg._ORIG_SDPA[0] = gemma4_like, None
        mg.patch_muse_glimmer_banded_sliding_attention()
        installed = registry["sdpa"]
        assert installed is not gemma4_like
        assert getattr(installed, "_unsloth_gemma4_flash", False) is True
        assert getattr(installed, "_unsloth_muse_glimmer_banded", False) is True
        mg.unpatch_muse_glimmer_banded_sliding_attention()
        assert registry["sdpa"] is gemma4_like
    finally:
        registry["sdpa"] = original
        mg._ORIG_SDPA[0] = prev_box
        # Restore exactly: popping the sentinel made gemma-4 wrap again and SDPA recurse.
        attrs = vars(mg._sdpa_maybe_muse_glimmer_banded)
        attrs.clear()
        attrs.update(prev_attrs)


def test_sentinel_test_leaves_a_live_chain_intact():
    gf = pytest.importorskip("unsloth_zoo.temporary_patches.gemma4_flash_sliding")
    registry = _sdpa_registry()
    saved = (registry["sdpa"], mg._ORIG_SDPA[0], gf._ORIG_SDPA[0])
    saved_attrs = (
        dict(vars(mg._sdpa_maybe_muse_glimmer_banded)),
        dict(vars(gf._sdpa_maybe_flash_sliding)),
    )

    def stock(module, q, k, v, mask, **kw):
        return "STOCK", None

    try:
        vars(mg._sdpa_maybe_muse_glimmer_banded).pop("_unsloth_gemma4_flash", None)
        registry["sdpa"], mg._ORIG_SDPA[0], gf._ORIG_SDPA[0] = stock, None, None
        gf.patch_gemma4_flash_sliding()
        mg.patch_muse_glimmer_banded_sliding_attention()
        assert registry["sdpa"] is mg._sdpa_maybe_muse_glimmer_banded

        test_patch_preserves_wrapped_router_sentinels()

        gf.patch_gemma4_flash_sliding()
        mg.patch_muse_glimmer_banded_sliding_attention()
        assert gf._ORIG_SDPA[0] is stock
        assert mg._ORIG_SDPA[0] is gf._sdpa_maybe_flash_sliding
    finally:
        registry["sdpa"], mg._ORIG_SDPA[0], gf._ORIG_SDPA[0] = saved
        for function, attrs in zip(
            (mg._sdpa_maybe_muse_glimmer_banded, gf._sdpa_maybe_flash_sliding), saved_attrs
        ):
            vars(function).clear()
            vars(function).update(attrs)


@pytest.fixture
def fresh_sdpa_chain():
    gf = pytest.importorskip("unsloth_zoo.temporary_patches.gemma4_flash_sliding")
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    registry = _sdpa_registry()
    routers = mg._sdpa_maybe_muse_glimmer_banded, gf._sdpa_maybe_flash_sliding
    saved = registry["sdpa"], mg._ORIG_SDPA[0], gf._ORIG_SDPA[0], [dict(vars(router)) for router in routers]
    for router in routers: vars(router).clear()
    registry["sdpa"], mg._ORIG_SDPA[0], gf._ORIG_SDPA[0] = sdpa_attention_forward, None, None

    def install():
        gf.patch_gemma4_flash_sliding()
        mg.patch_muse_glimmer_banded_sliding_attention()

    install()
    yield registry, gf, install
    registry["sdpa"], mg._ORIG_SDPA[0], gf._ORIG_SDPA[0], attrs = saved
    for router, old in zip(routers, attrs):
        vars(router).clear()
        vars(router).update(old)


LAYERS = ["sliding_attention", "sliding_attention", "full_attention"] * 2
TINY = dict(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_attention_heads = 2, num_key_value_heads = 1,
            head_dim = 16, num_hidden_layers = len(LAYERS), layer_types = LAYERS, sliding_window = 4)


def _tiny_gemma4():
    pytest.importorskip("transformers.models.gemma4")
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    return Gemma4ForCausalLM(Gemma4TextConfig(
        **TINY, global_head_dim = 16, num_global_key_value_heads = 1, hidden_size_per_layer_input = 0))


def _tiny_muse():
    pytest.importorskip("transformers.models.muse_glimmer")
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
    return MuseGlimmerForConditionalGeneration(MuseGlimmerConfig(text_config = TINY, vision_config = dict(
        hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2)))


@pytest.mark.parametrize("build", [_tiny_gemma4, _tiny_muse], ids = ["gemma4", "muse_glimmer"])
def test_a_users_sdpa_wrapper_keeps_the_fast_path_in_every_sliding_layer(build, fresh_sdpa_chain):
    registry, gf, install = fresh_sdpa_chain
    torch.manual_seed(0)
    model = build().eval()
    model.set_attn_implementation("sdpa")
    ids = torch.arange(3, 51)[None]

    def run():
        counters = gf._ENGAGED, gf._BANDED_ENGAGED, gf._CAUSAL_ENGAGED, mg._ENGAGED, mg._BANDED_ENGAGED
        before = sum(c[0] for c in counters)
        with torch.no_grad(): logits = model(input_ids = ids).logits
        return logits, sum(c[0] for c in counters) - before

    logits, engaged = run()
    assert engaged == LAYERS.count("sliding_attention")
    ours, calls = registry["sdpa"], []

    def users_wrapper(*args, **kwargs):
        calls.append(1)
        return ours(*args, **kwargs)

    registry["sdpa"] = users_wrapper
    install()  # the next model load
    assert registry["sdpa"] is users_wrapper
    again, engaged = run()
    assert engaged == LAYERS.count("sliding_attention") and len(calls) == len(LAYERS)
    assert torch.equal(logits, again)

    registry["sdpa"] = gf._ORIG_SDPA[0]
    install()
    assert registry["sdpa"] is ours and run()[1] == LAYERS.count("sliding_attention")


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
