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

"""Residual LoRA inits (PiSSA, OLoRA, CorDA, LoftQ, LoRA-GA) on the CPU backend, which never imports
unsloth.models: the same `_unsloth_initial_lora` snapshot the GPU get_peft_model takes, the LoRA-GA save in PEFT's
converted form (mirrors of unsloth.models._utils), and the RL / preference reference.

A residual init rewrites W into W - s * B0 @ A0, so `disable_adapter()`, the reference of GRPO / RLOO / DPO / KTO /
Online DPO / distillation, scores the residual base, a model that never existed. Once a snapshot exists,
`disable_adapter()` re-enables the snapshot layers with A0 / B0 swapped in and LoRA dropout off (the initial model),
then puts the trained Parameters back, with no in-place write. Unsloth's GPU wrapper does the same swap; whichever
runs first re-enables the layers and the other then skips them. A zero init takes no snapshot and installs nothing.
UNSLOTH_REF_INITIAL_LORA=0 keeps the adapters-off reference."""

import contextlib
import functools
import math
import os

import torch

__all__ = ["snapshot_residual_lora_init", "install_initial_lora_reference", "swap_in_initial_lora"]

RESIDUAL_INIT_LORA_WEIGHTS = ("pissa", "olora", "corda", "loftq", "lora_ga")


def _lora_factors(module):
    """(adapter, A holder, A attr, B holder, B attr): Linear / Conv keep factors as `.weight` of lora_A / lora_B
    modules, Embedding as entries of the lora_embedding_A / lora_embedding_B ParameterDicts."""
    lora_A = getattr(module, "lora_A", None)
    if isinstance(lora_A, torch.nn.ModuleDict):
        for k in lora_A:
            yield k, lora_A[k], "weight", module.lora_B[k], "weight"
    lora_embedding_A = getattr(module, "lora_embedding_A", None)
    if isinstance(lora_embedding_A, torch.nn.ParameterDict):
        for k in lora_embedding_A:
            yield k, lora_embedding_A, k, module.lora_embedding_B, k


def snapshot_residual_lora_init(model, init_lora_weights):
    if not isinstance(init_lora_weights, str):
        return
    if init_lora_weights.split("_niter_")[0] not in RESIDUAL_INIT_LORA_WEIGHTS:
        return
    # The scale the base rewrite used: LoftQ fits B0 @ A0 to W - Q unscaled, the others subtract s * B0 @ A0.
    unscaled = init_lora_weights == "loftq"
    seen = False
    for module in model.modules():
        initial = {
            k: (
                getattr(a, a_name).detach().clone(),
                getattr(b, b_name).detach().clone(),
                1.0 if unscaled else module.scaling[k],
            )
            for k, a, a_name, b, b_name in _lora_factors(module)
        }
        if initial:
            module._unsloth_initial_lora = initial
            seen = True
    if seen:
        install_initial_lora_reference()
    if init_lora_weights in CONVERT_ON_SAVE_LORA_WEIGHTS:
        save_lora_relative_to_original_base(model)


# PEFT cannot rebuild these residual bases when it loads an adapter (LoRA-GA needs the training gradients and
# silently falls back to a random init), so a native adapter reloads onto the wrong base.
CONVERT_ON_SAVE_LORA_WEIGHTS = ("lora_ga",)



def _configured_scaling(model, module, k):
    # What a reload computes from the saved r and alpha; the live scale moves with set_scale / scale_layer.
    r, alpha = module.r[k], module.lora_alpha[k]
    return alpha / (math.sqrt(r) if getattr(model.peft_config.get(k), "use_rslora", False) else r)


def _residual_lora_rows(model, adapters):
    from transformers.pytorch_utils import Conv1D
    for name, module in model.named_modules():
        initial = getattr(module, "_unsloth_initial_lora", None)
        if not initial or not isinstance(getattr(module, "lora_A", None), torch.nn.ModuleDict):
            continue
        # LoRA-GA only rewrites Linear / Conv1D bases; embeddings and convolutions keep PEFT's default init.
        if not isinstance(module.get_base_layer(), (torch.nn.Linear, Conv1D)):
            continue
        for k in initial:
            if k in adapters and k in module.lora_A:
                yield module, k, name


def _unconverted_patterns(model, converted, adapter):
    import re
    from peft.tuners.lora import LoraLayer

    ranks, alphas = {}, {}
    for name, module in model.named_modules():
        if id(module) in converted or not isinstance(module, LoraLayer):
            continue
        if adapter not in getattr(module, "r", {}):
            continue
        key = re.escape(name.removeprefix("base_model.model."))
        ranks[key] = module.r[adapter]
        alphas[key] = module.lora_alpha[adapter]
    return ranks, alphas


def _convertible_adapters(model, selected):
    names = set()
    for k in selected:
        config = model.peft_config.get(k)
        if config is None or getattr(config, "use_dora", False):
            continue
        if config.use_rslora and (config.rank_pattern or config.alpha_pattern):
            continue  # PEFT refuses this conversion too
        names.add(k)
    return names


def save_lora_relative_to_original_base(model):
    """Saves (and pushes) write PEFT's `path_initial_model_for_weight_conversion` form: a plain rank-2r LoRA on the
    original base, `c * [B * s / c, -B0 * s0 / c] @ [A; A0]` with c the configured scale, which doubling r and alpha
    keeps, s the live one and s0 the initial one (1 for LoftQ), loadable anywhere.
    `load_adapter` into this live model, as Trainer resume and load_best_model_at_end do, slices it back to rank r."""
    import inspect
    import json
    import os

    # On the model: patch_saving_functions later rebinds save_pretrained around this wrapper.
    if getattr(model, "_unsloth_residual_save", False):
        return
    original_save = model.save_pretrained
    original_load = model.load_adapter
    save_signature = inspect.signature(original_save)

    def _converted_state_dict(rows, state_dict):
        state_dict = dict(model.state_dict() if state_dict is None else state_dict)
        for module, k, name in rows:
            key_A, key_B = f"{name}.lora_A.{k}.weight", f"{name}.lora_B.{k}.weight"
            A0, B0, scaling0 = module._unsloth_initial_lora[k]
            configured = _configured_scaling(model, module, k)
            if key_A not in state_dict or key_B not in state_dict or not scaling0 or not configured:
                return None
            A, B = state_dict[key_A].detach(), state_dict[key_B].detach()
            state_dict[key_A] = torch.cat([A, A0.to(A)], 0)
            state_dict[key_B] = torch.cat(
                [B * (module.scaling[k] / configured), -B0.to(B) * (scaling0 / configured)], 1
            )
        return state_dict

    @functools.wraps(original_save)
    def save_pretrained(save_directory, *args, **kwargs):
        bound = save_signature.bind_partial(save_directory, *args, **kwargs).arguments
        if bound.get("path_initial_model_for_weight_conversion") is not None:
            return original_save(save_directory, *args, **kwargs)
        extra = bound.get("kwargs", {})
        selected = bound.get("selected_adapters")
        adapters = _convertible_adapters(
            model, list(model.peft_config) if selected is None else selected
        )
        rows = list(_residual_lora_rows(model, adapters))
        state_dict = _converted_state_dict(rows, extra.get("state_dict")) if rows else None
        if state_dict is None:
            return original_save(save_directory, *args, **kwargs)
        out = original_save(save_directory, *args, **{**kwargs, "state_dict": state_dict})
        if bound.get("is_main_process", True):
            for k in {k for _, k, _ in rows}:
                folder = save_directory if k == "default" else os.path.join(save_directory, k)
                path = os.path.join(folder, "adapter_config.json")
                with open(path, encoding = "utf-8") as f:
                    config = json.load(f)
                # Same rewrite as PEFT's save_pretrained(path_initial_model_for_weight_conversion = ...).
                config["init_lora_weights"] = True
                config["r"] *= 2
                config["lora_alpha"] *= 2**0.5 if config.get("use_rslora") else 2
                kept = _unconverted_patterns(model, {id(m) for m, j, _ in rows if j == k}, k)
                for pattern, pinned in zip(("rank_pattern", "alpha_pattern"), kept):
                    doubled = {key: 2 * v for key, v in (config.get(pattern) or {}).items()}
                    if pinned or doubled:
                        config[pattern] = {**pinned, **doubled}
                config.pop("lora_ga_config", None)
                with open(path, "w", encoding = "utf-8") as f:
                    # No sort_keys: PEFT matches patterns first-come, and the exact pins go first.
                    json.dump(config, f, indent = 2)
        return out

    @functools.wraps(original_load)
    def load_adapter(
        model_id,
        adapter_name = None,
        *args,
        **kwargs,
    ):
        native = None
        if adapter_name in model.peft_config and isinstance(model_id, (str, os.PathLike)):
            folder = os.path.join(os.fspath(model_id), kwargs.get("subfolder") or "")
            if os.path.isdir(folder):
                native = _native_from_converted(model, adapter_name, folder)
        if native is None:
            return original_load(model_id, adapter_name, *args, **kwargs)
        import shutil
        import tempfile
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            save_file(
                native, os.path.join(tmp, "adapter_model.safetensors"), metadata = {"format": "pt"}
            )
            shutil.copy(os.path.join(folder, "adapter_config.json"), tmp)
            kwargs.pop("subfolder", None)
            return original_load(tmp, adapter_name, *args, **kwargs)

    model._unsloth_residual_save = True
    model.save_pretrained = save_pretrained
    model.load_adapter = load_adapter


@torch.no_grad()
def _native_from_converted(model, adapter_name, folder):
    """Rank-r weights of a converted adapter for the live residual model, or None if `folder` is not one.
    A differing snapshot (a fresh run re-initialized) has its base re-based onto the saved A0 / B0."""
    import os

    if not any(
        os.path.isfile(os.path.join(folder, n))
        for n in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        return None
    rows = list(_residual_lora_rows(model, {adapter_name}))
    if not rows:
        return None
    from peft.utils import load_peft_weights

    weights = load_peft_weights(folder, device = "cpu")
    plan = []
    for module, k, name in rows:
        key_A, key_B = f"{name}.lora_A.weight", f"{name}.lora_B.weight"
        A, B = weights.get(key_A), weights.get(key_B)
        r = module.lora_A[k].weight.shape[0]
        if A is None or B is None or A.shape[0] != 2 * r or B.shape[1] != 2 * r:
            return None
        plan.append((module, k, key_A, key_B, r))
    for module, k, key_A, key_B, r in plan:
        A, B = weights[key_A], weights[key_B]
        A0_live, B0_live, scaling0 = module._unsloth_initial_lora[k]
        configured = _configured_scaling(model, module, k)
        A0, B0 = A[r:].to(A0_live), (-B[:, r:] * (configured / scaling0)).to(B0_live)
        weights[key_A] = A[:r].contiguous()
        weights[key_B] = (B[:, :r] * (configured / module.scaling[k])).contiguous()
        if not (torch.equal(A0, A0_live) and torch.equal(B0, B0_live)):
            base = module.get_base_layer().weight
            delta = scaling0 * (B0_live.float() @ A0_live.float() - B0.float() @ A0.float())
            if getattr(module, "fan_in_fan_out", False):
                delta = delta.T
            # In place on the parameter (no_grad), not through .data: the version bump invalidates
            # anything keyed on it, such as the QAT fake quantized weight cache.
            base.add_(delta.to(base))
            module._unsloth_initial_lora[k] = (A0.clone(), B0.clone(), scaling0)
    return weights


_WARNED = set()


def _warn_once(reason):
    if reason in _WARNED:
        return
    _WARNED.add(reason)
    from unsloth_zoo.log import logger

    logger.warning(
        f"Unsloth: the reference model of a residual LoRA init (PiSSA, OLoRA, ...) stays the residual base: {reason}."
    )


@contextlib.contextmanager
def swap_in_initial_lora(model):
    """Call inside disable_adapter(): re-enables the snapshot layers with their initial factors, then undoes it."""
    swapped = []  # (holder, attr, original Parameter)
    enabled = []  # layers re-enabled here
    dropouts = []  # dropout modules put in eval mode here
    try:
        for module in model.modules():
            initial = getattr(module, "_unsloth_initial_lora", None)
            if not initial or getattr(module, "merged", False) or not getattr(module, "disable_adapters", False):
                continue
            active = getattr(module, "active_adapters", None)
            if active is None:
                continue
            active = [active] if isinstance(active, str) else list(active)
            if not active or any(k not in initial for k in active):
                _warn_once("an active adapter has no initial snapshot")
                continue
            if any(getattr(module, "use_dora", {}).get(k, False) for k in active):
                _warn_once("DoRA is not supported")
                continue
            if any(getattr(module, "lora_bias", {}).get(k, False) for k in active):
                _warn_once("lora_bias is not supported")
                continue
            if all(not initial[k][2] for k in active):
                continue  # lora_alpha = 0: the base rewrite was a no-op
            for k, a, a_name, b, b_name in _lora_factors(module):
                if k not in active:
                    continue
                A0, B0, _ = initial[k]
                for holder, attr, value in ((a, a_name, A0), (b, b_name, B0)):
                    live = getattr(holder, attr)
                    swapped.append((holder, attr, live))
                    setattr(holder, attr, torch.nn.Parameter(value.to(live), requires_grad = False))
                dropout = getattr(module, "lora_dropout", None)
                dropout = dropout[k] if dropout is not None and k in dropout else None
                if dropout is not None and dropout.training:
                    dropout.training = False
                    dropouts.append(dropout)
            module._disable_adapters = False
            enabled.append(module)
        yield
    finally:
        for module in enabled:
            module._disable_adapters = True
        for dropout in dropouts:
            dropout.training = True
        for holder, attr, live in reversed(swapped):
            setattr(holder, attr, live)


def install_initial_lora_reference():
    """Wrap PeftModel.disable_adapter once, on the first residual snapshot: a zero init never pays for it."""
    from peft import PeftModel

    original = PeftModel.disable_adapter
    if getattr(original, "_unsloth_initial_lora_reference", False):
        return

    @functools.wraps(original)
    @contextlib.contextmanager
    def disable_adapter(self):
        with original(self):
            if os.environ.get("UNSLOTH_REF_INITIAL_LORA", "1") == "0":
                yield
            else:
                with swap_in_initial_lora(self):
                    yield

    disable_adapter._unsloth_initial_lora_reference = True
    PeftModel.disable_adapter = disable_adapter
