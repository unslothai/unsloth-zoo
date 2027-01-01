# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Installs the fused lm_head + cross_entropy forward on ForCausalLM classes; UNSLOTH_FUSED_FORWARD=0 disables."""

from __future__ import annotations

__all__ = [
    "install_modeling_import_hook",
    "install_for_module",
    "install_for_class",
    "register_canonical",
    "audit",
    "is_enabled",
    "mark_model",
    "require_model_marker",
    "EMPTY_LOGITS",
    "unsloth_fused_lm_head_loss",
    "nested_causal_lm_loss",
]

import ast
import builtins
import dis
import functools
import hashlib
import importlib.abc
import importlib.util
import inspect
import linecache
import logging
import os
import sys
import textwrap
import threading
import warnings
from typing import Any

from .ast_rewriter import (
    inline_softcap_modules, restore_softcap_modules, rewrite_count_aware_ce_spliced, rewrite_forward_source,
)
from .cross_entropy_loss import unsloth_count_aware_cross_entropy, unsloth_loss_count_kwargs
from .forward_adapter import EMPTY_LOGITS, unsloth_fused_lm_head_loss
from .aux_loss import rewrite_aux_loss_ga, unscaled_extra_loss_terms, unsloth_ga_scale_aux_loss
from unsloth_zoo.model_patches_on_import import WATCHED, run_model_patches
from unsloth_zoo.model_marker import is_unsloth_model, mark_model, require_model_marker


logger = logging.getLogger("unsloth_zoo.fused_forward")

_MIN_TRANSFORMERS = (4, 56, 0)

_REGISTRY_LOCK = threading.RLock()
_PATCHED: dict[str, dict[str, Any]] = {}   # qualname -> {tier, kind, hash, module}
_UNMATCHED: dict[str, str] = {}            # qualname -> reason
_FAILED: dict[str, str] = {}               # qualname -> error
_CANONICAL_FORWARDS: dict[str, Any] = {}   # forward_hash -> replacement forward fn

_INSTALL_DONE = False


def _fuses_model(module) -> bool:
    # Class-wide forward: plain transformers models must keep their logits.
    return is_unsloth_model(module)


def is_enabled() -> bool:
    return os.environ.get("UNSLOTH_FUSED_FORWARD", "1") != "0"


def register_canonical(forward_hash: str, replacement_forward) -> None:
    """Use this forward for classes whose forward has this structural hash, skipping the AST rewrite."""
    with _REGISTRY_LOCK:
        _CANONICAL_FORWARDS[forward_hash] = replacement_forward


def audit() -> dict[str, Any]:
    with _REGISTRY_LOCK:
        return {
            "enabled": is_enabled(),
            "n_patched": len(_PATCHED),
            "n_unmatched": len(_UNMATCHED),
            "n_failed": len(_FAILED),
            "patched": dict(_PATCHED),
            "unmatched": dict(_UNMATCHED),
            "failed": dict(_FAILED),
            "canonical_hashes_registered": sorted(_CANONICAL_FORWARDS),
        }


def _transformers_version_ok() -> bool:
    try:
        import transformers  # noqa: PLC0415
    except Exception:
        return False
    v = getattr(transformers, "__version__", "0.0.0")
    parts = []
    for chunk in v.split("+")[0].split("."):
        try:
            parts.append(int(chunk))
        except ValueError:
            parts.append(0)
        if len(parts) == 3:
            break
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts) >= _MIN_TRANSFORMERS


def _unresolved_globals(code, ns) -> set:
    """Globals that code loads, nested code included, that resolve in neither ns nor builtins."""
    _builtin_names = set(dir(builtins))
    missing, seen, stack = set(), set(), [code]
    while stack:
        c = stack.pop()
        for ins in dis.get_instructions(c):
            if (
                ins.opname == "LOAD_GLOBAL"
                and ins.argval not in ns
                and ins.argval not in _builtin_names
            ):
                missing.add(ins.argval)
        for const in c.co_consts:
            if isinstance(const, type(code)) and id(const) not in seen:
                seen.add(id(const))
                stack.append(const)
    return missing


def _structural_hash(fn) -> str | None:
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return None
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    # Strip docstrings so cosmetic changes do not bust the hash.
    _BODY_HOLDERS = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for node in ast.walk(tree):
        if not isinstance(node, _BODY_HOLDERS):
            continue
        body = node.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body.pop(0)
    return hashlib.sha256(
        ast.dump(tree, annotate_fields=False, include_attributes=False).encode()
    ).hexdigest()[:16]


_LINEAR_HEAD_ATTRS = {
    "lm_head",
    "output_projection",
    "embed_out",
    "proj_out",
    "generator_lm_head",
    "head",
    "logits_dense",
    "codec_head",
}


def _is_eligible_class(cls) -> bool:
    # ForConditionalGeneration uses aligned labels, but the fused kernel hardcodes a causal shift.
    name = getattr(cls, "__name__", "")
    if not name.endswith("ForCausalLM"):
        return False
    if not hasattr(cls, "forward"):
        return False
    return True


def _head_built_as_linear(cls, head_attr) -> bool:
    """False if __init__ builds the head from a non-Linear class (RobertaLMHead has no .weight)."""
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
        except (OSError, TypeError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and any(ast.unparse(t) == f"self.{head_attr}" for t in node.targets)):
                return "Linear" in ast.unparse(node.value.func).rsplit(".", 1)[-1]
    return True


# Pinned at import: a later rebinding of the module symbol must not pass as stock.
try:
    from transformers.loss.loss_utils import ForCausalLMLoss as _STOCK_CAUSAL_LM_LOSS
except ImportError:
    _STOCK_CAUSAL_LM_LOSS = None


def _can_fuse_loss(loss_function):
    # A self-reference, not a bool: functools.wraps copies attributes onto custom wrappers.
    return loss_function is not None and getattr(loss_function, "_unsloth_fused_loss", _STOCK_CAUSAL_LM_LOSS) is loss_function


def _decoder_only(cls):
    return not getattr(getattr(cls, "config_class", None), "is_encoder_decoder", False)


def _nested_causal_lm(cls, source) -> bool:
    try:
        fn = ast.parse(textwrap.dedent(source)).body[0]
    except (SyntaxError, IndexError):
        return False
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and ast.unparse(n.func) == "self.language_model"]
    if (
        "labels" not in {a.arg for a in (*fn.args.args, *fn.args.kwonlyargs)}
        or len(calls) != 1
        or any(k.arg == "labels" for k in calls[0].keywords)
        or all(k.arg is not None for k in calls[0].keywords)
        # Qwen 2 Audio in Transformers 4 stretches the labels itself.
        or any(isinstance(n, ast.Name) and n.id == "labels" and isinstance(n.ctx, ast.Store) for n in ast.walk(fn))
    ):
        return False
    built = {}
    for klass in reversed(cls.__mro__):
        try:
            init = ast.parse(textwrap.dedent(inspect.getsource(klass.__dict__["__init__"])))
        except (KeyError, OSError, TypeError, SyntaxError):
            continue
        for node in ast.walk(init):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                built.update({ast.unparse(t): ast.unparse(node.value.func) for t in node.targets})
    return "self.lm_head" not in built and "ForCausalLM" in built.get("self.language_model", "")


def nested_causal_lm_loss(mask_padding = False):
    """Gives labels to the nested causal LM. mask_padding: Llama 4 in Transformers 4 leaves out targets with attention_mask 0."""
    import torch

    def decorate(forward):

        def run(self, *args, **kwargs):
            labels = kwargs.get("labels")
            if labels is None:
                return forward(self, *args, **kwargs)
            unlabelled = {**kwargs, "labels": None}
            if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
                return forward(self, *args, **unlabelled)
            inner, keep, return_dict = self.language_model, kwargs.get("logits_to_keep"), kwargs.get("return_dict")
            if return_dict is None:
                return_dict = getattr(self.config, "return_dict", True)
            if (
                os.environ.get("UNSLOTH_RETURN_LOGITS", "0") != "0"
                or not _fuses_model(self)
                or not _can_fuse_loss(getattr(self, "loss_function", None))
                or return_dict is False
                # Dynamo cannot trace the fused loss (mark_dynamic) when the whole model is compiled.
                or torch.compiler.is_compiling()
                or not (keep is None or (isinstance(keep, int) and keep == 0))
            ):
                return forward(self, *args, **kwargs)
            losses = []
            # A resize leaves the inner vocab_size stale; its stock loss reshapes logits by it.
            vocab_size = self.config.get_text_config().vocab_size
            if getattr(inner, "vocab_size", vocab_size) != vocab_size:
                inner.vocab_size = vocab_size

            def give(module, inner_args, inner_kwargs):
                embeds, mask, target = inner_kwargs.get("inputs_embeds"), inner_kwargs.get("attention_mask"), labels
                if embeds is None or embeds.shape[:2] != labels.shape:
                    return None
                if mask_padding and mask is not None:
                    # Prefix tuning makes the mask longer than the labels.
                    target = labels.masked_fill(mask[:, -labels.shape[1]:].to(labels.device) == 0, -100)
                return inner_args, {**inner_kwargs, "labels": target}

            def take(module, inner_args, output):
                losses.append((getattr(output, "loss", None), getattr(output, "logits", None)))

            if hasattr(self, "accelerator_scaler"):
                inner.accelerator_scaler = self.accelerator_scaler
            handles = [inner.register_forward_pre_hook(give, with_kwargs = True), inner.register_forward_hook(take)]
            try:
                outputs = forward(self, *args, **unlabelled)
            finally:
                for handle in handles:
                    handle.remove()
            if not losses or losses[-1][0] is None:
                return forward(self, *args, **kwargs)
            loss, logits = losses[-1]
            return type(outputs)(**{**outputs, "loss": loss, "logits": logits})

        @functools.wraps(forward)
        def wrapped(self, *args, **kwargs):
            outputs = run(self, *args, **kwargs)
            if kwargs.get("output_router_logits") and isinstance(outputs, dict) and not hasattr(outputs, "aux_loss"):
                # Llama 4 returns no router logits; TRL 1.10 to 1.14 reads aux_loss anyway.
                outputs["aux_loss"] = torch.zeros((), device = self.device)
            return outputs

        return wrapped

    return decorate


def install_for_class(cls) -> bool:
    if not is_enabled():
        return False
    if not _transformers_version_ok():
        return False
    if not _is_eligible_class(cls):
        return False
    qn = getattr(cls, "__qualname__", cls.__name__)
    with _REGISTRY_LOCK:
        if qn in _PATCHED:
            return True

    forward = cls.forward
    fhash = _structural_hash(forward)

    if fhash is not None:
        replacement = _CANONICAL_FORWARDS.get(fhash)
        if replacement is not None:
            try:
                replacement.__qualname__ = forward.__qualname__
                replacement.__module__ = forward.__module__
            except Exception:
                pass
            cls.forward = replacement
            with _REGISTRY_LOCK:
                _PATCHED[qn] = {
                    "tier": "1-function-override",
                    "kind": cls.__name__,
                    "hash": fhash,
                    "module": getattr(cls, "__module__", ""),
                }
            return True

    try:
        src = textwrap.dedent(inspect.getsource(forward))
    except (OSError, TypeError) as exc:
        with _REGISTRY_LOCK:
            _UNMATCHED[qn] = f"source-unavailable: {exc}"
        return False

    new_src, cap = rewrite_forward_source(inline_softcap_modules(src, cls), hidden_states = _decoder_only(cls))
    # The materialised branches call the softcap module as upstream does (forward hooks run).
    new_src = restore_softcap_modules(new_src, cls)
    tier = "2-ast-triplet"
    unshifted = False
    if new_src is None and ".deprecated." in getattr(cls, "__module__", ""):
        new_src, shifted = rewrite_count_aware_ce_spliced(src)
        if new_src is not None:
            tier, unshifted = "3-count-aware-ce", not shifted
    if new_src is None:
        with _REGISTRY_LOCK:
            _UNMATCHED[qn] = "no-canonical-triplet"
        return False
    new_src = rewrite_aux_loss_ga(new_src)
    if tier == "3-count-aware-ce" and unscaled_extra_loss_terms(new_src):
        # A count-aware CE beside a term still added in full would give that term G times its weight.
        with _REGISTRY_LOCK:
            _UNMATCHED[qn] = "unscaled-extra-loss-term"
        return False
    # Composite heads (e.g. BigBirdOnlyMLMHead) lack .weight/.bias and would crash inside the adapter.
    if cap is not None and (
        cap.head_attr not in _LINEAR_HEAD_ATTRS or not _head_built_as_linear(cls, cap.head_attr)
    ):
        with _REGISTRY_LOCK:
            _UNMATCHED[qn] = f"non-linear-head: {cap.head_attr}"
        return False

    # getsource unwraps decorators, and the wrapper's __globals__ lack the modeling helpers.
    _base_forward = inspect.unwrap(forward)
    ns = dict(getattr(_base_forward, "__globals__", {}) or {})
    if _base_forward is not forward:
        for _name, _value in (getattr(forward, "__globals__", {}) or {}).items():
            ns.setdefault(_name, _value)
    # Dynamo < 2.14 resolves globals with __name__ on sys.modules[__name__], which lacks the names added here.
    ns.pop("__name__", None)
    ns["unsloth_fused_lm_head_loss"] = unsloth_fused_lm_head_loss
    ns["_can_fuse_loss"] = _can_fuse_loss
    ns["_fuses_model"] = _fuses_model
    ns["unsloth_count_aware_cross_entropy"] = unsloth_count_aware_cross_entropy
    ns["unsloth_loss_count_kwargs"] = unsloth_loss_count_kwargs
    ns["EMPTY_LOGITS"] = EMPTY_LOGITS
    ns["unsloth_ga_scale_aux_loss"] = unsloth_ga_scale_aux_loss
    # The rewritten body reads UNSLOTH_RETURN_LOGITS via os.environ.get.
    ns.setdefault("os", os)
    try:
        from transformers.utils.generic import can_return_tuple
        ns.setdefault("can_return_tuple", can_return_tuple)
    except Exception:
        pass
    # Rewritten forwards may reference output classes such as CausalLMOutputWithPast.
    try:
        import transformers.modeling_outputs as _mo
        for _name in dir(_mo):
            if _name.startswith("_"):
                continue
            ns.setdefault(_name, getattr(_mo, _name))
    except Exception:
        pass
    # Lets inspect.getsource and tracebacks see the rewritten body.
    synthetic_path = f"<unsloth-fused:{qn}>"
    linecache.cache[synthetic_path] = (
        len(new_src), None,
        [line + "\n" for line in new_src.splitlines()],
        synthetic_path,
    )
    try:
        code = compile(new_src, synthetic_path, "exec")
        exec(code, ns)
    except Exception as exc:
        with _REGISTRY_LOCK:
            _FAILED[qn] = f"compile-or-exec: {type(exc).__name__}: {exc}"
        return False

    new_forward = ns.get(forward.__name__)
    if not callable(new_forward):
        with _REGISTRY_LOCK:
            _FAILED[qn] = "rewritten-forward-missing"
        return False
    try:
        new_forward.__qualname__ = forward.__qualname__
        new_forward.__module__ = forward.__module__
        new_forward.__doc__ = forward.__doc__
        # The exec namespace has no __name__, so decorated bodies start with __module__ None.
        inner = inspect.unwrap(new_forward)
        if inner is not new_forward:
            inner.__module__ = forward.__module__
    except Exception:
        pass

    # Skip a body with unresolvable names: it would crash mid-training.
    _missing = _unresolved_globals(new_forward.__code__, ns)
    if _missing:
        with _REGISTRY_LOCK:
            _FAILED[qn] = f"unresolved-globals: {sorted(_missing)}"
        logger.warning(
            "Unsloth fused-forward skipped for %s: unresolved name(s) %s; "
            "keeping original forward.", qn, sorted(_missing),
        )
        return False

    cls.forward = new_forward
    if "UNSLOTH_RETURN_HIDDEN_STATES" in new_src:
        # Set on the function, not the class, so a later forward does not inherit it.
        new_forward.__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__ = new_forward
    if unshifted:
        cls._unsloth_counts_unshifted_labels = True
    with _REGISTRY_LOCK:
        _PATCHED[qn] = {
            "tier": tier,
            "kind": cls.__name__,
            "hash": fhash,
            "module": getattr(cls, "__module__", ""),
            "head_attr": cap.head_attr if cap is not None else None,
        }
    return True


def install_for_module(module) -> int:
    if not is_enabled():
        return 0
    if not _transformers_version_ok():
        return 0
    name = getattr(module, "__name__", "")
    if not (name.startswith("transformers.models.") and ".modeling_" in name):
        return 0
    n = 0
    for attr in dir(module):
        try:
            obj = getattr(module, attr)
        except Exception:
            continue
        if not isinstance(obj, type):
            continue
        if getattr(obj, "__module__", "") != name:
            continue  # skip re-exports
        try:
            if install_for_class(obj):
                n += 1
        except Exception as exc:
            qn = getattr(obj, "__qualname__", obj.__name__)
            with _REGISTRY_LOCK:
                _FAILED[qn] = f"install: {type(exc).__name__}: {exc}"
    return n


class _ModelingLoader(importlib.abc.Loader):
    def __init__(self, inner):
        self._inner = inner

    # Explicit, not __getattr__: hasattr and mock.patch.object look these up on the type.
    def get_source(self, name):
        return self._inner.get_source(name)

    def get_code(self, name):
        return self._inner.get_code(name)

    def get_filename(self, name):
        return self._inner.get_filename(name)

    def is_package(self, name):
        return self._inner.is_package(name)

    def create_module(self, spec):
        if hasattr(self._inner, "create_module"):
            return self._inner.create_module(spec)
        return None

    def exec_module(self, module):
        self._inner.exec_module(module)
        name = getattr(module, "__name__", "")
        try:
            if ".modeling_" in name:
                install_for_module(module)
        except Exception as exc:
            logger.debug(
                "unsloth fused-forward install_for_module failed for %s: %s",
                name, exc,
            )
        run_model_patches(name)


class _ModelingFinder(importlib.abc.MetaPathFinder):
    PREFIX = "transformers.models."

    def find_spec(self, fullname, path, target=None):
        if not (fullname.startswith(self.PREFIX) and ".modeling_" in fullname or fullname in WATCHED):
            return None
        if fullname in sys.modules:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:
                continue
            if spec is None or spec.loader is None:
                continue
            spec.loader = _ModelingLoader(spec.loader)
            return spec
        return None


def install_modeling_import_hook() -> bool:
    """Hook modeling imports and scan loaded modules; False if disabled or transformers is missing or too old."""
    global _INSTALL_DONE
    if _INSTALL_DONE:
        return True
    if not is_enabled():
        return False
    if not _transformers_version_ok():
        warnings.warn(
            "Unsloth fused-forward install skipped: requires transformers >= "
            f"{'.'.join(map(str, _MIN_TRANSFORMERS))}.",
            stacklevel=2,
        )
        return False
    if not any(isinstance(f, _ModelingFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _ModelingFinder())
    for name in list(sys.modules):
        if name.startswith("transformers.models.") and ".modeling_" in name:
            mod = sys.modules.get(name)
            if mod is None:
                continue
            try:
                install_for_module(mod)
            except Exception:
                continue
    _INSTALL_DONE = True
    return True
