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
"""PEFT maps gate/up/down_proj in target_modules to expert stacks, so same-named Linears go in target_parameters."""

import functools
import json
import os
import re

__all__ = ["patch_portable_expert_adapters", "write_portable_expert_configs"]

_TRAINED = "unsloth_trained_targets"
_FIELDS = (
    "target_modules", "target_parameters", "rank_pattern", "alpha_pattern", "layers_to_transform", "layers_pattern",
)
_EXPERT_NAMES = ("gate_proj", "up_proj", "down_proj")


def _peft_rewrites_targets(model):
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    try:
        from transformers.conversion_mapping import _MODEL_TO_CONVERSION_PATTERN as families
    except Exception:
        return False  # transformers 4: no fused stacks
    return model_type == "qwen2_moe" or families.get(model_type) in ("qwen2_moe", "mixtral")


def _portable_config(peft_model, adapter_name, config):
    base = peft_model.get_base_model()
    if not _peft_rewrites_targets(base):
        return None
    modules, stacks, leaves = [], {}, {}
    for name, module in base.named_modules():
        leaves.setdefault(name.rsplit(".", 1)[-1], set()).add(name)
        if any(adapter_name in (getattr(module, key, None) or ()) for key in ("lora_A", "lora_embedding_A")):
            if getattr(module, "parameter_name", None):
                stacks[f"{name.replace('.base_layer', '')}.{module.parameter_name}"] = module.parameter_name
            elif hasattr(module, "base_layer"):
                modules.append(name)
    linears = [name for name in modules if name.rsplit(".", 1)[-1] in _EXPERT_NAMES]
    named = any(name in str(config.get("target_modules")) for name in _EXPERT_NAMES)  # even if it matched no Linear
    if not stacks or not (linears or named):
        return None
    out = dict(config, layers_to_transform = None, layers_pattern = None)
    out["auto_mapping"] = {**(config.get("auto_mapping") or {}), _TRAINED: {k: config.get(k) for k in _FIELDS}}
    others = set(modules) - set(linears)
    whole = {leaf for leaf, names in leaves.items() if names <= others}
    trained = set(stacks.values()) | {name.rsplit(".", 1)[-1] for name in linears}
    # Some servers match on each entry's last part; PEFT skips gate_up_proj and maps experts.down_proj onto the stack.
    listed = {"gate_up_proj"} if trained & {"gate_proj", "up_proj", "gate_up_proj"} else set()
    listed |= {"experts.down_proj"} if "down_proj" in trained else set()
    out["target_modules"] = sorted(
        whole | listed | {name for name in others if name.rsplit(".", 1)[-1] not in whole}
    )
    out["target_parameters"] = [*(config.get("target_parameters") or ()), *(f"{name}.weight" for name in linears)]
    for field in ("rank_pattern", "alpha_pattern"):
        patterns = config.get(field) or {}
        exact, used, kept = {}, set(), set()
        for name in [*modules, *stacks]:  # a down_proj pattern also sets the expert stack
            key = next((key for key in patterns if re.match(rf"(.*\.)?({key})$", name)), None)
            if key is None or name not in linears:
                kept.add(key)
            else:  # PEFT asks for the parameter, vLLM for the module
                exact[re.escape(name) + r"(\.weight)?"] = patterns[key]
                used.add(key)
        out[field] = {**exact, **{key: patterns[key] for key in patterns if key in kept or key not in used}}
    return out


def write_portable_expert_configs(peft_model, save_directory, selected_adapters = None):
    """Rewrite the adapter_config.json files PEFT has just written; never fails the save."""
    if selected_adapters is None:
        selected_adapters = list(getattr(peft_model, "peft_config", None) or ())
    for adapter_name in selected_adapters:
        folder = save_directory if adapter_name == "default" else os.path.join(save_directory, adapter_name)
        path = os.path.join(folder, "adapter_config.json")
        try:
            if not os.path.isfile(path):
                continue
            with open(path, encoding = "utf-8") as f:
                config = json.load(f)
            if _TRAINED in (config.get("auto_mapping") or {}):
                continue
            config = _portable_config(peft_model, adapter_name, config)
            if config is not None:
                with open(path + ".tmp", "w", encoding = "utf-8") as f:
                    f.write(json.dumps(config, indent = 2, sort_keys = True))
                os.replace(path + ".tmp", path)
        except Exception as error:
            print(f"Unsloth: The adapter is saved, but {path} could not be made loadable without Unsloth: {error}")


def _wrap_save(original):
    @functools.wraps(original)
    def save_pretrained(self, save_directory, *args, **kwargs):
        result = original(self, save_directory, *args, **kwargs)
        if kwargs.get("is_main_process", args[3] if len(args) > 3 else True):
            selected = kwargs.get("selected_adapters", args[1] if len(args) > 1 else None)
            write_portable_expert_configs(self, save_directory, selected)
        return result

    save_pretrained._unsloth_portable_experts = True
    return save_pretrained


def _wrap_config_load(original):
    @functools.wraps(original)
    def from_pretrained(cls, *args, **kwargs):
        config = original(cls, *args, **kwargs)
        mapping = getattr(config, "auto_mapping", None)
        trained = mapping.pop(_TRAINED, None) if isinstance(mapping, dict) else None
        if isinstance(trained, dict):
            config.auto_mapping = mapping or None
            for field in _FIELDS:
                value = trained.get(field)
                setattr(config, field, set(value) if field == "target_modules" and isinstance(value, list) else value)
        return config

    from_pretrained._unsloth_portable_experts = True
    return classmethod(from_pretrained)


def patch_portable_expert_adapters(save = True):
    try:
        from peft import PeftModel
        from peft.config import PeftConfigMixin
    except Exception:
        return
    if not getattr(PeftConfigMixin.from_pretrained, "_unsloth_portable_experts", False):
        PeftConfigMixin.from_pretrained = _wrap_config_load(PeftConfigMixin.from_pretrained.__func__)
    if save and not getattr(PeftModel.save_pretrained, "_unsloth_portable_experts", False):
        PeftModel.save_pretrained = _wrap_save(PeftModel.save_pretrained)
