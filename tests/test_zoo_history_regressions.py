# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import importlib

import pytest



def test_temporary_patches_utils_all_entries_are_valid_attributes():
    from unsloth_zoo.temporary_patches import utils

    missing = [
        name for name in utils.__all__
        if not hasattr(utils, name)
    ]
    assert not missing, (
        f"temporary_patches.utils.__all__ lists names that are not "
        f"actual module attributes: {missing}. Most likely cause: a "
        "missing comma between two entries causing Python to "
        "silently concatenate the two strings (the regression "
        "fixed in #617)."
    )


def test_temporary_patches_utils_no_concatenated_all_entries():
    from unsloth_zoo.temporary_patches import utils
    import re

    camel_boundary = re.compile(r"[a-z][A-Z]")
    suspicious = []
    for name in utils.__all__:
        if name.startswith("_"):
            continue
        if "_" not in name:
            continue
        if camel_boundary.search(name):
            suspicious.append(name)
    assert not suspicious, (
        "Suspicious __all__ entries (likely two concatenated names): "
        f"{suspicious}. This is the bug class fixed in zoo PR #617 "
        "(missing comma between adjacent string literals in __all__)."
    )


def test_temporary_patches_utils_known_public_names_present():
    from unsloth_zoo.temporary_patches import utils

    expected = ["raise_error", "Unpack", "patch_function"]
    for name in expected:
        assert name in utils.__all__, (
            f"Public name {name!r} missing from temporary_patches.utils.__all__"
        )
        assert hasattr(utils, name), (
            f"Public name {name!r} listed in __all__ but not on module"
        )



def test_higher_precision_softmax_idempotent():
    from unsloth_zoo.compiler import higher_precision_softmax

    src = (
        "attn_weights = nn.functional.softmax(attn_weights, dim=-1)\n"
        "probs = F.softmax(combined_logits, dim=-1)\n"
        "routing_weights = torch.nn.functional.softmax(concatenated_gate_logits, dim=-1)\n"
    )

    once  = higher_precision_softmax(src)
    twice = higher_precision_softmax(once)
    assert once == twice, (
        "higher_precision_softmax is NOT idempotent -- second pass "
        "changed the source. Likely the lookahead `(?!\\s*\\.to(...)`"
        " was lost.\n--- once ---\n"
        f"{once}\n--- twice ---\n{twice}"
    )


def test_higher_precision_softmax_does_not_double_cast():
    from unsloth_zoo.compiler import higher_precision_softmax

    already_rewritten = (
        "attn_weights = nn.functional.softmax(attn_weights, dim=-1, "
        "dtype = torch.float32).to(attn_weights.dtype)\n"
    )
    out = higher_precision_softmax(already_rewritten)
    assert ".dtype).to(" not in out.replace(
        # Tolerate ONE `.to(<var>.dtype)` per call -- bug emits TWO.
        ").to(attn_weights.dtype)", "", 1,
    ), (
        f"higher_precision_softmax appended a duplicate .to(..) cast:\n{out}"
    )


# device_synchronize/device_empty_cache must not raise on partial backends (xpu sync raises).


def test_device_synchronize_tolerates_partial_backend():
    from unsloth_zoo.device_type import device_synchronize

    device_synchronize()


def test_device_type_module_has_expected_helpers():
    import unsloth_zoo.device_type as dt

    expected = [
        "DEVICE_TYPE",
        "device_synchronize",
    ]
    missing = [name for name in expected if not hasattr(dt, name)]
    assert not missing, (
        f"unsloth_zoo.device_type missing expected helpers: {missing}"
    )



def test_rl_replacements_registration_survived_grpo_refactor():
    from unsloth_zoo import rl_replacements as rr

    expected_min = {
        "calculate_pad_tokens_in_prompt",
        "create_completion_attention_mask",
        "left_pack_padding",
        "sanitize_logprob",
    }
    missing = expected_min - set(rr.RL_REPLACEMENTS.keys())
    assert not missing, (
        f"RL_REPLACEMENTS dict lost public-API key(s) after a refactor: "
        f"{sorted(missing)}. Recheck the `RL_REPLACEMENTS[name] = fn` "
        f"lines below each definition in rl_replacements.py."
    )


# PR 690: BlockMask from flex_attention reaching eager attention raises TypeError on +=.


def test_gpt_oss_wrap_has_flex_attention_inference_guard():
    import ast
    import inspect
    from unsloth_zoo.temporary_patches import gpt_oss as _M

    src = inspect.getsource(_M.patch_GptOssModel)
    tree = ast.parse(src)

    wrap_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "wrap":
            for inner in ast.walk(node):
                if (
                    isinstance(inner, ast.FunctionDef)
                    and inner.name == "return_attention_mask"
                ):
                    wrap_fn = inner
                    break
        if wrap_fn is not None:
            break

    assert wrap_fn is not None, "wrap.return_attention_mask not found"

    body_src = ast.unparse(wrap_fn)
    assert (
        '"flex_attention"' in body_src or "'flex_attention'" in body_src
    ) and "_attn_implementation" in body_src, (
        "wrap(f) for create_causal_mask must read config._attn_implementation "
        "and short-circuit the flex_attention case on the inference branch. "
        "Without this the eager forward receives a BlockMask and crashes "
        "with TypeError: unsupported operand type(s) for +=: 'Tensor' "
        "and 'BlockMask'. See PR #690."
    )


def test_gpt_oss_patched_model_forward_has_flex_attention_guard():
    """The patched forward needs its own flex_attention guard, separate from wrap's."""
    import ast
    import inspect
    from unsloth_zoo.temporary_patches import gpt_oss as _M

    src = inspect.getsource(_M.patch_GptOssModel)
    tree = ast.parse(src)

    forward_fn = next(
        (n for n in ast.walk(tree)
         if isinstance(n, ast.FunctionDef) and n.name == "forward"),
        None,
    )
    assert forward_fn is not None, "patched GptOssModel.forward not found"
    body = ast.unparse(forward_fn)

    assert (
        ('"flex_attention"' in body or "'flex_attention'" in body)
        and "_attn_implementation" in body
    ), (
        "patched GptOssModel.forward must guard against "
        "_attn_implementation == 'flex_attention' independently of "
        "wrap's own guard. Without this, the forward's "
        "causal_mask_mapping construction leaks a BlockMask to the "
        "eager attention path. See PR #690."
    )


def test_gpt_oss_eager_attention_aligns_kv_to_mask():
    """Each forward is checked separately so that a shared closure still passes."""
    import ast
    import inspect
    from unsloth_zoo.temporary_patches import gpt_oss as _M

    src = inspect.getsource(_M.patch_GptOssAttention)

    assert "_align_kv_to_mask" in src, (
        "patch_GptOssAttention must define _align_kv_to_mask (PR #691) "
        "so eager attention can survive KV-vs-mask length mismatches "
        "from pre-allocated caches on transformers 5.x + torch < 2.11."
    )

    tree = ast.parse(src)
    forwards = {
        node.name: ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.endswith("eager_attention_forward")
    }
    aliases = {
        target.id: node.value.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    used = {
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id.endswith("eager_attention_forward")
    }
    unchecked = {name for name in used if aliases.get(name, name) not in forwards}
    assert used and not unchecked, f"eager forwards this test cannot find: {sorted(unchecked) or 'all'}"

    missing_calls = [
        name for name, body in forwards.items()
        if "_align_kv_to_mask(" not in body
    ]
    assert not missing_calls, (
        f"Eager forward(s) missing _align_kv_to_mask call: {missing_calls}. "
        "Without the alignment these paths crash with 'tensor a (N) vs "
        "tensor b (M)' on transformers 5.x + torch < 2.11."
    )


# Hard-coded 4.x mask kwargs broke when 5.x renamed/dropped them; PR 690 filters via inspect.


def test_gpt_oss_model_forward_uses_inspect_filtered_mask_kwargs():
    import inspect
    from unsloth_zoo.temporary_patches import gpt_oss as _M

    src = inspect.getsource(_M.patch_GptOssModel)
    has_inspect_filter = (
        "_build_mask_kwargs" in src
        or "_ccm_params" in src
        or "inspect.signature(create_causal_mask).parameters" in src
    )
    assert has_inspect_filter, (
        "patch_GptOssModel must filter mask kwargs by the actual factory "
        "signature so the patch works on both transformers 4.57.6 "
        "(input_embeds + cache_position) and transformers 5.x "
        "(inputs_embeds, no cache_position). See PR #690."
    )


# Exec+eval raised NameError on Python 3.13+ (PEP 667) with bitsandbytes < 0.46.0; issue 311.


def _install_fake_bnb_and_peft(monkeypatch, bnb_version, with_peft_leaf=True):
    import sys
    import types

    # monkeypatch.setenv makes teardown restore UNSLOTH_PATCHED, which the function under test sets.
    import os
    monkeypatch.setenv("UNSLOTH_PATCHED", os.environ.get("UNSLOTH_PATCHED", "0"))

    def _fake_layer_class():
        class _Layer:
            def forward(self):
                return "ok"
        return _Layer

    bnb = types.ModuleType("bitsandbytes")
    bnb.__version__ = bnb_version
    bnb_nn = types.ModuleType("bitsandbytes.nn")
    bnb_modules = types.ModuleType("bitsandbytes.nn.modules")
    bnb_modules.Linear4bit = _fake_layer_class()
    bnb.nn = bnb_nn
    bnb_nn.modules = bnb_modules

    for name, mod in [
        ("bitsandbytes", bnb),
        ("bitsandbytes.nn", bnb_nn),
        ("bitsandbytes.nn.modules", bnb_modules),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    peft_leaf = None
    if with_peft_leaf:
        peft = types.ModuleType("peft")
        peft_tuners = types.ModuleType("peft.tuners")
        peft_lora = types.ModuleType("peft.tuners.lora")
        peft_leaf = types.ModuleType("peft.tuners.lora.bnb")
        peft_leaf.Linear4bit = _fake_layer_class()
        for name, mod in [
            ("peft", peft),
            ("peft.tuners", peft_tuners),
            ("peft.tuners.lora", peft_lora),
            ("peft.tuners.lora.bnb", peft_leaf),
        ]:
            monkeypatch.setitem(sys.modules, name, mod)
    else:
        peft = types.ModuleType("peft")
        monkeypatch.setitem(sys.modules, "peft", peft)
        for name in ["peft.tuners", "peft.tuners.lora", "peft.tuners.lora.bnb"]:
            monkeypatch.delitem(sys.modules, name, raising=False)

    return bnb_modules, peft_leaf


def test_patch_compiling_bitsandbytes_old_bnb_wraps_without_nameerror(monkeypatch):
    from unsloth_zoo.patching_utils import patch_compiling_bitsandbytes

    bnb_modules, peft_leaf = _install_fake_bnb_and_peft(monkeypatch, "0.45.5")
    patch_compiling_bitsandbytes()

    assert hasattr(bnb_modules.Linear4bit.forward, "__wrapped__"), (
        "bitsandbytes.nn.modules forwards were not dynamo-disabled on the "
        "< 0.46.0 branch. If this raises NameError instead, the exec/eval "
        "import pattern regressed (PEP 667, fixed in #710)."
    )
    assert hasattr(peft_leaf.Linear4bit.forward, "__wrapped__"), (
        "peft.tuners.lora.bnb forwards were not dynamo-disabled on the "
        "< 0.46.0 branch (the exact failure mode of issue #311)."
    )


def test_patch_compiling_bitsandbytes_idempotent(monkeypatch):
    from unsloth_zoo.patching_utils import patch_compiling_bitsandbytes

    bnb_modules, _ = _install_fake_bnb_and_peft(monkeypatch, "0.45.5")
    patch_compiling_bitsandbytes()
    first = bnb_modules.Linear4bit.forward
    patch_compiling_bitsandbytes()
    second = bnb_modules.Linear4bit.forward

    assert first is second, "forward was re-wrapped on a second call"
    assert not hasattr(first.__wrapped__, "__wrapped__"), "double wrap detected"


def test_patch_compiling_bitsandbytes_new_bnb_is_noop(monkeypatch):
    from unsloth_zoo.patching_utils import patch_compiling_bitsandbytes

    bnb_modules, peft_leaf = _install_fake_bnb_and_peft(monkeypatch, "0.46.0")
    patch_compiling_bitsandbytes()

    assert not hasattr(bnb_modules.Linear4bit.forward, "__wrapped__")
    assert not hasattr(peft_leaf.Linear4bit.forward, "__wrapped__")


def test_patch_compiling_bitsandbytes_missing_peft_helpful_error(monkeypatch):
    import pytest
    from unsloth_zoo.patching_utils import patch_compiling_bitsandbytes

    _install_fake_bnb_and_peft(monkeypatch, "0.45.5", with_peft_leaf=False)
    with pytest.raises(ImportError, match="pip install peft") as excinfo:
        patch_compiling_bitsandbytes()
    assert excinfo.value.__cause__ is not None, (
        "the original ImportError must be chained (raise ... from e) so an "
        "installed-but-broken peft stays debuggable"
    )


# Gemma-4 E-series KV sharing: use_cache=False plus checkpointing (transformers issue 45242).
def test_gemma4_kv_shared_patches_registered():
    import inspect
    from unsloth_zoo.temporary_patches import gemma4 as _M
    from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES

    names = {getattr(p, "__name__", "") for p in TEMPORARY_PATCHES}
    assert "patch_Gemma4TextModel_forward_kv_shared_no_cache" in names
    assert "patch_Gemma4Model_forward_kv_shared_no_cache" in names
    for fn in (_M.patch_Gemma4TextModel_forward_kv_shared_no_cache,
               _M.patch_Gemma4Model_forward_kv_shared_no_cache):
        src = inspect.getsource(fn)
        assert "_patch_forward_for_kv_shared_no_cache" in src and "_patch_gemma4_attention_carrier" in src, (
            "the shared-KV fix must install both the model carrier-attacher and the "
            "attention carrier patch; do not reduce it to a no-op"
        )


def test_gemma4_shared_kv_carrier_semantics():
    from unsloth_zoo.temporary_patches.gemma4 import _Gemma4SharedKVCarrier
    c = _Gemma4SharedKVCarrier()
    assert c.shared_layers == {}
    k, v = object(), object()
    assert c.update(k, v, 0) == (k, v)
    assert c.get_seq_length() == 0
    c.shared_layers[3] = (k, v)
    assert c.shared_layers[3] == (k, v)


def test_gemma4_capability_gate(monkeypatch):
    import sys, types, inspect
    from unsloth_zoo.temporary_patches import gemma4 as _M

    class _Buggy:
        def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
            return None
    class _Fixed:
        def forward(self, hidden_states, position_embeddings, attention_mask, shared_kv_states, past_key_values=None, **kw):
            return None
    assert "shared_kv_states" not in inspect.signature(_Buggy.forward).parameters
    assert "shared_kv_states" in inspect.signature(_Fixed.forward).parameters

    import transformers.models as tm
    pkg = types.ModuleType("transformers.models.gemma4")
    leaf = types.ModuleType("transformers.models.gemma4.modeling_gemma4")
    pkg.modeling_gemma4 = leaf
    monkeypatch.setitem(sys.modules, "transformers.models.gemma4", pkg)
    monkeypatch.setitem(sys.modules, "transformers.models.gemma4.modeling_gemma4", leaf)
    monkeypatch.setattr(tm, "gemma4", pkg, raising=False)

    leaf.Gemma4TextAttention = _Buggy
    assert _M._gemma4_kv_sharing_needs_cache() is True
    leaf.Gemma4TextAttention = _Fixed
    assert _M._gemma4_kv_sharing_needs_cache() is False


def test_gemma4_attention_carrier_substitution():
    from unsloth_zoo.temporary_patches.gemma4 import (
        _make_gemma4_attention_carrier_forward, _Gemma4SharedKVCarrier,
    )
    seen = {}
    def orig(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
        seen["pkv"] = past_key_values
        return "ok"
    wrapped = _make_gemma4_attention_carrier_forward(orig)

    class M:
        pass
    m = M(); carrier = _Gemma4SharedKVCarrier(); m._unsloth_shared_kv_carrier = carrier
    wrapped(m, "h", "pe", "am", past_key_values=None)
    assert seen["pkv"] is carrier, "None past_key_values must be replaced by the carrier"
    real = object()
    wrapped(m, "h", "pe", "am", past_key_values=real)
    assert seen["pkv"] is real, "a real cache must NOT be replaced"
    m2 = M()
    wrapped(m2, "h", "pe", "am", past_key_values=None)
    assert seen["pkv"] is None, "without a carrier, pass through unchanged"


def test_gemma4_clear_shared_kv_carrier_releases_kv():
    from unsloth_zoo.temporary_patches.gemma4 import (
        _Gemma4SharedKVCarrier, _gemma4_clear_shared_kv_carrier,
    )

    class _Attn:
        pass

    a0, a1 = _Attn(), _Attn()
    carrier = _Gemma4SharedKVCarrier()
    carrier.shared_layers[0] = ("k", "v")
    a0._unsloth_shared_kv_carrier = carrier
    a1._unsloth_shared_kv_carrier = carrier

    class _Model:
        pass

    model = _Model()
    model._unsloth_gemma4_attns = [a0, a1]

    _gemma4_clear_shared_kv_carrier(model)
    assert carrier.shared_layers == {}, "producer K/V must be released"
    assert not hasattr(a0, "_unsloth_shared_kv_carrier"), "carrier attr must be removed"
    assert not hasattr(a1, "_unsloth_shared_kv_carrier")

    model2 = _Model()
    _gemma4_clear_shared_kv_carrier(model2)
    model3 = _Model(); model3._unsloth_gemma4_attns = []
    _gemma4_clear_shared_kv_carrier(model3)


def test_gemma4_force_nonreentrant_checkpointing(monkeypatch):
    import functools
    import torch.utils.checkpoint as _ckpt
    from unsloth_zoo.temporary_patches import gemma4 as g4
    from unsloth_zoo.temporary_patches.gemma4 import _gemma4_force_nonreentrant_checkpointing

    def _pristine(function, *args, use_reentrant=None, **kw):
        return ("pristine", use_reentrant)
    def unsloth_checkpoint(function, *args, **kw):
        return "shim"
    unsloth_checkpoint.__name__ = "unsloth_checkpoint"
    def unsloth_offloaded_gradient_checkpoint(function, *args, **kw):
        return "shim2"
    unsloth_offloaded_gradient_checkpoint.__name__ = "unsloth_offloaded_gradient_checkpoint"
    # With both checkpoint and _old_checkpoint shimmed, the import-captured pristine must be used.
    monkeypatch.setattr(_ckpt, "checkpoint", unsloth_checkpoint, raising=False)
    monkeypatch.setattr(_ckpt, "_old_checkpoint", unsloth_offloaded_gradient_checkpoint, raising=False)
    monkeypatch.setattr(g4, "_PRISTINE_TORCH_CHECKPOINT", _pristine, raising=False)
    # Clear any stashed pristine so the import-captured and _old_checkpoint paths are exercised.
    monkeypatch.delattr(_ckpt, "_unsloth_pristine_checkpoint", raising=False)

    Gemma4TextAttention = type("Gemma4TextAttention", (), {})
    OtherAttention = type("OtherAttention", (), {})

    class _Layer:
        def __init__(self, attn_cls, gc, is_shared=False, existing="ORIG"):
            self.self_attn = attn_cls()
            self.self_attn.is_kv_shared_layer = is_shared
            self.gradient_checkpointing = gc
            self._gradient_checkpointing_func = existing

    # This user checkpoint kwarg must survive the override.
    on = _Layer(Gemma4TextAttention, True, is_shared=True,
                existing=functools.partial(unsloth_checkpoint, use_reentrant=True, preserve_rng_state=False))
    off = _Layer(Gemma4TextAttention, False)
    other = _Layer(OtherAttention, True)

    class _Model:
        # modules() must expose the attentions so KV sharing can be detected.
        def modules(self):
            return [self, on, on.self_attn, off, off.self_attn, other, other.self_attn]
    m = _Model()

    _gemma4_force_nonreentrant_checkpointing(m)

    plain = _Layer(Gemma4TextAttention, True)
    class _ModelNoShare:
        def modules(self):
            return [self, plain, plain.self_attn]
    mns = _ModelNoShare()
    _gemma4_force_nonreentrant_checkpointing(mns)
    assert plain._gradient_checkpointing_func == "ORIG", "no-KV-sharing model must be untouched"

    f = on._gradient_checkpointing_func
    assert isinstance(f, functools.partial), "checkpointed gemma-4 layer must be overridden"
    assert f.func is _pristine, "must resolve the PRISTINE checkpoint past stacked shims"
    assert f.keywords.get("use_reentrant") is False, "must force non-reentrant"
    assert f.keywords.get("preserve_rng_state") is False, "must preserve user checkpoint kwargs"
    assert off._gradient_checkpointing_func == "ORIG", "non-checkpointed layer left alone"
    assert other._gradient_checkpointing_func == "ORIG", "non-gemma-4 layer left alone"

    monkeypatch.setattr(g4, "_PRISTINE_TORCH_CHECKPOINT", None, raising=False)
    monkeypatch.setattr(_ckpt, "_old_checkpoint", _pristine, raising=False)
    on2 = _Layer(Gemma4TextAttention, True, is_shared=True)
    class _Model2:
        def modules(self):
            return [self, on2, on2.self_attn]
    _gemma4_force_nonreentrant_checkpointing(_Model2())
    assert on2._gradient_checkpointing_func.func is _pristine, "fallback must unwrap _old_checkpoint"


def test_gemma4_pristine_checkpoint_recovered_via_set_once_capture(monkeypatch):
    import torch.utils.checkpoint as _ckpt
    from unsloth_zoo import gradient_checkpointing as gc
    from unsloth_zoo.temporary_patches import gemma4 as g4

    real = _ckpt.checkpoint

    monkeypatch.setattr(g4, "_PRISTINE_TORCH_CHECKPOINT", None, raising=False)
    monkeypatch.delattr(_ckpt, "_unsloth_pristine_checkpoint", raising=False)

    gc._capture_pristine_checkpoint_once()
    assert getattr(_ckpt, "_unsloth_pristine_checkpoint", None) is real

    # With two stacked shims, unwrapping _old_checkpoint alone would only reach a shim.
    def unsloth_offloaded_gradient_checkpoint(*a, **k):
        raise AssertionError("a shim must never be returned as the pristine checkpoint")
    unsloth_offloaded_gradient_checkpoint.__name__ = "unsloth_offloaded_gradient_checkpoint"
    def unsloth_checkpoint(*a, **k):
        raise AssertionError("a shim must never be returned as the pristine checkpoint")
    unsloth_checkpoint.__name__ = "unsloth_checkpoint"
    monkeypatch.setattr(_ckpt, "_old_checkpoint", unsloth_offloaded_gradient_checkpoint, raising=False)
    monkeypatch.setattr(_ckpt, "checkpoint", unsloth_checkpoint, raising=False)

    assert g4._resolve_pristine_checkpoint(_ckpt) is real, (
        "set-once capture must recover the pristine checkpoint despite stacked shims"
    )
    # cleanup the attr we created (monkeypatch.delattr above only records absence)
    if hasattr(_ckpt, "_unsloth_pristine_checkpoint"):
        del _ckpt._unsloth_pristine_checkpoint


def _make_gemma4_fake_model(torch, *, kv_shared, checkpointed):
    Gemma4TextAttention = type("Gemma4TextAttention", (), {})

    class _Layer:
        def __init__(self):
            self.self_attn = Gemma4TextAttention()
            self.self_attn.is_kv_shared_layer = kv_shared
            self.gradient_checkpointing = checkpointed

    layer = _Layer()

    class _Model:
        def modules(self):
            return [self, layer, layer.self_attn]

    return _Model()


def test_gemma4_carrier_rejects_two_forwards_only_when_unsafe():
    import torch
    import pytest
    from unsloth_zoo.temporary_patches.gemma4 import _make_kv_shared_use_cache_false_safe_forward

    w = torch.nn.Parameter(torch.randn(4, 4))

    def _orig(self, x):
        return x @ w

    wrapped = _make_kv_shared_use_cache_false_safe_forward(_orig, attach_carrier=True)
    x = torch.randn(2, 4, requires_grad=True)

    m = _make_gemma4_fake_model(torch, kv_shared=True, checkpointed=True)
    out1 = wrapped(m, x)
    assert getattr(m, "_unsloth_gemma4_carrier_outstanding", False) is True
    with pytest.raises(RuntimeError, match="two forward passes before a single backward"):
        wrapped(m, x)
    out1.sum().backward()
    assert getattr(m, "_unsloth_gemma4_carrier_outstanding", False) is False
    wrapped(m, x)
    assert getattr(m, "_unsloth_gemma4_carrier_outstanding", False) is True

    m_noshare = _make_gemma4_fake_model(torch, kv_shared=False, checkpointed=True)
    wrapped(m_noshare, x)
    wrapped(m_noshare, x)
    assert getattr(m_noshare, "_unsloth_gemma4_carrier_outstanding", False) is False

    # With checkpointing off, backward never re-reads the carrier, so overlapping forwards are safe.
    m_nockpt = _make_gemma4_fake_model(torch, kv_shared=True, checkpointed=False)
    wrapped(m_nockpt, x)
    wrapped(m_nockpt, x)
    assert getattr(m_nockpt, "_unsloth_gemma4_carrier_outstanding", False) is False

    m_eval = _make_gemma4_fake_model(torch, kv_shared=True, checkpointed=True)
    with torch.no_grad():
        wrapped(m_eval, x)
    assert getattr(m_eval, "_unsloth_gemma4_carrier_outstanding", False) is False


# patch_gpt_oss_bnb4bit_auto must restore stock classes and drop stale compiled modules.


def test_invalidate_gpt_oss_compiled_module_drops_sys_modules_and_file(tmp_path, monkeypatch):
    import sys
    import types
    from unsloth_zoo.temporary_patches import gpt_oss as _M

    sys.modules["unsloth_compiled_module_gpt_oss"] = types.ModuleType(
        "unsloth_compiled_module_gpt_oss"
    )
    cache_dir = tmp_path / "unsloth_compiled_cache"
    cache_dir.mkdir()
    cache_file = cache_dir / "unsloth_compiled_module_gpt_oss.py"
    cache_file.write_text("# stale compiled module\n")
    monkeypatch.setenv("UNSLOTH_COMPILE_LOCATION", str(cache_dir))

    try:
        _M._invalidate_gpt_oss_compiled_module()
        assert "unsloth_compiled_module_gpt_oss" not in sys.modules, (
            "stale compiled module must be evicted from sys.modules"
        )
        assert not cache_file.exists(), (
            "stale on-disk compiled module .py must be deleted"
        )
        _M._invalidate_gpt_oss_compiled_module()
    finally:
        sys.modules.pop("unsloth_compiled_module_gpt_oss", None)


def test_gpt_oss_bnb4bit_auto_restores_and_invalidates_on_non_4bit_load():
    """The on-disk module sync is the sole cache invalidator, so the AST check pins it."""
    import ast
    import inspect
    from unsloth_zoo.temporary_patches import gpt_oss as _M

    src = inspect.getsource(_M.patch_gpt_oss_bnb4bit_auto)
    body = ast.unparse(ast.parse(src))

    assert "restore_gpt_oss_original" in body, (
        "non-bnb load must call restore_gpt_oss_original() so a stale BnB router "
        "swap from an earlier 4bit load does not break a later 16bit reload"
    )
    assert "_sync_gpt_oss_compiled_flavor" in body, (
        "must sync the compiled gpt_oss module to the current flavor on a "
        "bnb<->16bit mode switch (otherwise the wrong router/experts layout is "
        "re-installed); this is the sole compiled-module invalidator"
    )
    assert "UNSLOTH_GPT_OSS_BNB4BIT_PATCHED" in body, (
        "must track/clear the BNB4BIT_PATCHED flag to detect the mode switch"
    )


def test_sync_gpt_oss_compiled_flavor_drops_cross_process_stale_module(tmp_path, monkeypatch):
    """A fresh process has no in-process flag."""
    from unsloth_zoo.temporary_patches import gpt_oss as _M

    cache_dir = tmp_path / "unsloth_compiled_cache"
    cache_dir.mkdir()
    monkeypatch.setenv("UNSLOTH_COMPILE_LOCATION", str(cache_dir))
    module = cache_dir / "unsloth_compiled_module_gpt_oss.py"
    marker = cache_dir / ".unsloth_gpt_oss_compiled_flavor"

    module.write_text("# bnb-built\n")
    marker.write_text("bnb4bit")
    _M._sync_gpt_oss_compiled_flavor("stock")
    assert not module.exists(), "stale BnB module not invalidated for a fresh stock load"
    assert marker.read_text().strip() == "stock"

    module.write_text("# stock-built\n")
    marker.write_text("stock")
    before = module.read_text()
    _M._sync_gpt_oss_compiled_flavor("stock")
    assert module.exists() and module.read_text() == before, "matching flavor wrongly invalidated"

    module.write_text("# unknown\n")
    if marker.exists():
        marker.unlink()
    _M._sync_gpt_oss_compiled_flavor("stock")
    assert not module.exists(), "unmarked module not conservatively invalidated"


def test_patch_gpt_oss_auto_does_not_touch_cache_for_non_gpt_loads(tmp_path, monkeypatch):
    """The flavor sync is gated on gpt-oss: other loads must not delete its cache."""
    from unsloth_zoo.temporary_patches import gpt_oss as _M

    cache_dir = tmp_path / "unsloth_compiled_cache"
    cache_dir.mkdir()
    monkeypatch.setenv("UNSLOTH_COMPILE_LOCATION", str(cache_dir))
    module = cache_dir / "unsloth_compiled_module_gpt_oss.py"
    marker = cache_dir / ".unsloth_gpt_oss_compiled_flavor"
    module.write_text("# valid bnb4bit gpt-oss compiled module\n")
    marker.write_text("bnb4bit")
    before = module.read_text()

    monkeypatch.setenv("UNSLOTH_MODEL_NAME", "meta-llama/Llama-3.2-1B")
    monkeypatch.setenv("UNSLOTH_GPT_OSS_BNB4BIT_PATCHED", "0")
    _M.patch_gpt_oss_bnb4bit_auto()
    assert module.exists() and module.read_text() == before, (
        "loading a non-GPT model deleted the GPT-OSS compiled cache"
    )
