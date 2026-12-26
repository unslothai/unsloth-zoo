# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re
import warnings
from typing import Any

import pytest
import torch
import torch.nn as nn

import unsloth_zoo.temporary_patches  # noqa: F401  side effect: register patches
from unsloth_zoo.temporary_patches.moe_utils import moe_lora_b_expert_columns
from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES


# Mxfp4 / GptOss are deliberately unmatched: they use a different LoRA path.
_3D_PARAM_PATTERNS = [
    re.compile(r"self\.gate_up_proj\s*=\s*nn\.Parameter\("),
    re.compile(r"self\.down_proj\s*=\s*nn\.Parameter\("),
]


def _apply_all_temporary_patches() -> None:
    for fn in TEMPORARY_PATCHES:
        try:
            fn()
        except Exception:  # noqa: BLE001 - missing modules are fine here
            pass


def _iter_modeling_modules():
    import transformers.models as tm

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sub in pkgutil.iter_modules(tm.__path__):
            if sub.ispkg is False:
                continue
            try:
                pkg = importlib.import_module(f"transformers.models.{sub.name}")
            except Exception:
                continue
            for child in pkgutil.iter_modules(pkg.__path__):
                if not child.name.startswith("modeling_"):
                    continue
                try:
                    yield importlib.import_module(
                        f"transformers.models.{sub.name}.{child.name}",
                    )
                except Exception:
                    continue


def _looks_like_grouped_moe_experts(cls: type) -> bool:
    try:
        src = inspect.getsource(cls.__init__)
    except (OSError, TypeError):
        return False
    return all(p.search(src) for p in _3D_PARAM_PATTERNS)


def _has_unsloth_patched_forward(cls: type) -> bool:
    """patch_function stores the original as _original_<modeling_tail>_<ClassName>_forward."""
    cls_name = cls.__name__
    for attr in dir(cls):
        if attr.startswith("_original_") and attr.endswith(f"_{cls_name}_forward"):
            return True
    return False


def _discover_patched_moe_classes() -> list[type]:
    seen: set[type] = set()
    out: list[type] = []
    for modeling in _iter_modeling_modules():
        for name, obj in inspect.getmembers(modeling, inspect.isclass):
            if not isinstance(obj, type):
                continue
            if obj in seen:
                continue
            seen.add(obj)
            if getattr(obj, "__module__", None) != modeling.__name__:
                continue
            if not _has_unsloth_patched_forward(obj):
                continue
            if not _looks_like_grouped_moe_experts(obj):
                continue
            out.append(obj)
    return out


class _StubWrapper:
    def __init__(self, parameter_name: str, base: Any, peft_swapped: bool):
        self.parameter_name = parameter_name
        self._base = base
        self._did_swap_in_out_features = peft_swapped

    def get_base_layer(self):
        return self._base


def _try_instantiate_experts(cls: type):
    """Distinct dims keep PEFT dispatch unambiguous, with H > I and 2*I > H."""
    cfg_cls = _find_sibling_config(cls)
    if cfg_cls is None:
        return None
    overrides = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 12,
        "moe_intermediate_size": 10,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "n_routed_experts": 4,
        "num_local_experts": 4,
        "top_k_experts": 2,
        "first_k_dense_replace": 1,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 4,
        "v_head_dim": 4,
        "rms_norm_eps": 1e-6,
        "hidden_activation": "gelu_pytorch_tanh",
    }
    try:
        sig = inspect.signature(cfg_cls.__init__)
        kwargs = {k: v for k, v in overrides.items() if k in sig.parameters}
        cfg = cfg_cls(**kwargs)
    except Exception:
        return None
    for cfg_arg in (cfg, getattr(cfg, "text_config", None)):
        if cfg_arg is None:
            continue
        try:
            return cls(cfg_arg)
        except Exception:
            continue
        try:
            return cls(cfg_arg, layer_idx=0)
        except Exception:
            continue
    return None


def _find_sibling_config(cls: type):
    mod = importlib.import_module(cls.__module__)
    base = cls.__name__
    for suffix in ("Experts", "NaiveMoe", "MoEBlock", "MoeBlock", "MoE", "Moe"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    candidates = [
        base + "TextConfig",
        base + "Config",
        cls.__name__.split("Experts")[0] + "TextConfig",
        cls.__name__.split("Experts")[0] + "Config",
    ]
    for cand in candidates:
        cfg = getattr(mod, cand, None)
        if isinstance(cfg, type):
            return cfg
    return None


def _read_dims(experts) -> tuple[int, int] | None:
    H = getattr(experts, "hidden_dim", None)
    I = getattr(experts, "intermediate_dim", None)
    if H is None or I is None:
        return None
    return int(H), int(I)


def _parity_one(extractor, experts, name: str, in_dim: int, out_dim: int,
                peft_swap: bool, E: int = 4, R: int = 3) -> tuple[bool, str]:
    torch.manual_seed(0)
    if peft_swap:
        wA = torch.randn(E * R, out_dim)
        wB = torch.randn(in_dim, E * R)
    else:
        wA = torch.randn(E * R, in_dim)
        wB = torch.randn(out_dim, E * R)
    try:
        res = extractor(_StubWrapper(name, experts, peft_swap), wA, wB, 1.0, E)
    except Exception as ex:  # noqa: BLE001
        return False, f"extractor raised: {ex!r}"
    if res is None:
        return False, "extractor returned None"
    first, second = res[0], res[1]
    if tuple(first.shape) != (E, in_dim, R):
        return False, f"first.shape {tuple(first.shape)} != ({E},{in_dim},{R})"
    if tuple(second.shape) != (E, R, out_dim):
        return False, f"second.shape {tuple(second.shape)} != ({E},{R},{out_dim})"
    x = torch.randn(5, in_dim)
    for e in range(E):
        Ae = wA[e * R : (e + 1) * R]
        Be = wB[:, moe_lora_b_expert_columns(e, E, R)]
        naive = (x @ Be @ Ae) if peft_swap else (x @ Ae.T @ Be.T)
        via = (x @ first[e]) @ second[e]
        if not torch.allclose(via, naive, atol=1e-4, rtol=1e-4):
            return False, f"per-expert delta mismatch on expert {e}"
    return True, "ok"


def test_every_patched_moe_experts_class_has_lora_extractor():
    """PR 624: a 3D-expert class without an extractor crashes LoRA on PEFT 0.19+."""
    _apply_all_temporary_patches()

    patched = _discover_patched_moe_classes()
    if not patched:
        # Skip only if transformers lacks these classes; else patching or discovery broke.
        already = []
        for modeling in _iter_modeling_modules():
            for _name, cls in inspect.getmembers(modeling, inspect.isclass):
                if not isinstance(cls, type):
                    continue
                if getattr(cls, "__module__", None) != modeling.__name__:
                    continue
                if getattr(cls, "_unsloth_already_patched", False) is True:
                    already.append(f"{cls.__module__}.{cls.__name__}")
        if already:
            raise AssertionError(
                "Discovery produced zero patched MoE classes, but at "
                f"least one class carries `_unsloth_already_patched=True` "
                f"({already[:5]}). That means a patch fn ran to the end "
                "and announced itself, but `_has_unsloth_patched_forward` "
                "(which reads `_original_<modeling_tail>_<ClassName>_"
                "forward`) does not see it. Either `patch_function` "
                "stopped storing the original under that attribute name "
                "or the test helper drifted -- realign one or the other "
                "before re-converting this branch into a skip."
            )
        pytest.skip(
            "No patched MoE classes discovered AND no class in "
            "transformers.models.* carries `_unsloth_already_patched=True`. "
            "Either transformers is older than every grouped-MoE family "
            "unsloth_zoo targets, or every targeting patch fn raised "
            "before its `_unsloth_already_patched = True` line on this "
            "runtime (e.g. CPU-only spoof environments hit by some "
            "non-spoofed CUDA call inside a patch). Cells running a "
            "fully supported runtime still exercise the real assertion."
        )

    missing = [
        f"{c.__module__}.{c.__name__}"
        for c in patched
        if getattr(c, "_unsloth_lora_extractor_fn", None) is None
    ]
    assert not missing, (
        "The following transformers MoE classes have `_unsloth_already_patched"
        "=True` but no `_unsloth_lora_extractor_fn` registered. This is the "
        "exact regression PR #624 fixed for Gemma-4: LoRA training will crash "
        "on PEFT 0.19+ with `RuntimeError: contraction dimension of mat_a and "
        "mat_b must match` on the first training step. Register the extractor "
        f"in the patch function. Offenders: {missing}"
    )

    parity_failures = []
    for cls in patched:
        experts = _try_instantiate_experts(cls)
        if experts is None:
            continue
        dims = _read_dims(experts)
        if dims is None:
            continue
        H, I = dims
        ext = cls._unsloth_lora_extractor_fn
        for proj_name, in_dim, out_dim in [
            ("gate_up_proj", H, 2 * I),
            ("down_proj", I, H),
        ]:
            for peft_swap in (False, True):
                ok, msg = _parity_one(ext, experts, proj_name, in_dim, out_dim, peft_swap)
                if not ok:
                    parity_failures.append(
                        f"{cls.__name__}.{proj_name} swap={peft_swap}: {msg}"
                    )

    if parity_failures:
        pytest.fail(
            "Per-expert delta parity failed for some patched MoE families. "
            "This is independent of registration coverage but indicates an "
            "extractor orientation bug. Failures:\n  - "
            + "\n  - ".join(parity_failures)
        )
