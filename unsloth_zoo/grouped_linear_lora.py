# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""LoRA for block-diagonal grouped Linears (DeepSeek V4 / V4.1 o_a_proj)."""

import torch

__all__ = [
    "is_grouped_linear",
    "grouped_linear_classes",
    "install_grouped_linear_lora",
]


def is_grouped_linear(module):
    """A Linear whose weight [G * out, in] holds G blocks: input [..., G, in] gives [..., G, out]."""
    return (
        isinstance(module, torch.nn.Linear)
        and isinstance(getattr(module, "n_groups", None), int)
        and type(module).forward is not torch.nn.Linear.forward
    )


_LORA_CLS = None
_GROUPED_CLASSES = set()


def _refuse_dora(base):
    # Unsloth's DeepSeek V4.1 takes each group's own rows out of PEFT's DoRA output itself.
    if type(base).__name__ != "DeepseekV41GroupedLinear":
        raise NotImplementedError(
            f"Unsloth: use_dora = True is not supported on {type(base).__name__} (block-diagonal o_a_proj). "
            "Use plain LoRA, or leave o_a_proj out of target_modules."
        )


def _grouped_lora_linear_cls():
    global _LORA_CLS
    if _LORA_CLS is not None:
        return _LORA_CLS
    from peft.tuners.lora.layer import Linear as LoraLinear

    class DeepseekV41GroupedLoraLinear(LoraLinear):
        """A is shared; group g uses its own rows of B. B @ A keeps the weight's shape, so PEFT's merge still works."""
        # Same layout as unsloth's own grouped LoRA; tensor parallel reads the flag.
        _unsloth_grouped_lora = True

        def forward(self, x, *args, **kwargs):
            if (
                self.disable_adapters
                or self.merged
                or kwargs.get("adapter_names") is not None
                or not any(a in self.lora_A for a in self.active_adapters)
            ):
                return super().forward(x, *args, **kwargs)
            n_groups = self.get_base_layer().n_groups
            result = self.base_layer(x, *args, **kwargs)
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A:
                    continue
                if self.use_dora.get(active_adapter, False):
                    # Added to an already wrapped layer, so _create_new_module never saw it.
                    _refuse_dora(self.get_base_layer())
                    continue
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                h = lora_A(dropout(x.to(lora_A.weight.dtype)))  # [..., G, r]
                b = lora_B.weight.view(n_groups, -1, lora_B.weight.shape[-1])  # [G, out, r]
                delta = torch.einsum("...gr,gor->...go", h, b)
                if lora_B.bias is not None:
                    delta = delta + lora_B.bias.view(n_groups, -1)
                result = result + (delta * self.scaling[active_adapter]).to(result.dtype)
            return result

    _LORA_CLS = DeepseekV41GroupedLoraLinear
    return _LORA_CLS


def grouped_linear_classes(model):
    return {type(module) for module in model.modules() if is_grouped_linear(module)}


def install_grouped_linear_lora(classes):
    if not classes:
        return
    try:
        from peft.tuners.lora.model import LoraModel
        from peft.tuners.tuners_utils import BaseTunerLayer
    except Exception:
        return
    _GROUPED_CLASSES.update(classes)
    create = LoraModel.__dict__.get("_create_new_module")
    if create is None or getattr(getattr(create, "__func__", create), "_unsloth_dsv41_grouped", False):
        return
    original = create.__func__ if isinstance(create, staticmethod) else create

    def _create_new_module(lora_config, adapter_name, target, **kwargs):
        base = target.get_base_layer() if isinstance(target, BaseTunerLayer) else target
        # unsloth's GPU get_peft_model registers its own grouped LoRA as a PEFT custom module; that one wins.
        custom = getattr(lora_config, "_custom_modules", None) or {}
        if type(base) not in _GROUPED_CLASSES or any(isinstance(base, key) for key in custom):
            return original(lora_config, adapter_name, target, **kwargs)
        if getattr(lora_config, "use_dora", False):
            _refuse_dora(base)
            return original(lora_config, adapter_name, target, **kwargs)
        kwargs.pop("loaded_in_8bit", None)
        kwargs.pop("loaded_in_4bit", None)
        return _grouped_lora_linear_cls()(target, adapter_name, config = lora_config, **kwargs)

    # unsloth reads this name to see that the patch is in.
    _create_new_module._unsloth_dsv41_grouped = True
    _create_new_module.__wrapped__ = original
    LoraModel._create_new_module = staticmethod(_create_new_module)
