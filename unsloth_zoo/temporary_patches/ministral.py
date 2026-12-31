# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import torch
import inspect
from typing import Optional, Callable
from .common import TEMPORARY_PATCHES
from .utils import (
    patch_function,
    KWARGS_TYPE,
    raise_error,
    Cache,
    adapt_cache_kwarg,
    cache_kwarg_name,
    _renamed_cache_param,
)

def patch_MinistralAttention():
    try:
        import transformers.models.ministral.modeling_ministral
        from transformers.models.ministral.modeling_ministral import (
            apply_rotary_pos_emb,
            eager_attention_forward,
            ALL_ATTENTION_FUNCTIONS,
        )
    except Exception as e:
        return raise_error("MinistralAttention", e)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: KWARGS_TYPE,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # RoPE can promote Q/K past V's dtype (4-bit BNB), and SDPA needs one dtype: realign V.
        if value_states.dtype != query_states.dtype:
            value_states = value_states.to(query_states.dtype)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    # Keep the stock signature: transformers' _validate_model_kwargs inspects it for the real parameters.
    target_cls = transformers.models.ministral.modeling_ministral.MinistralAttention
    _original_forward_signature = inspect.signature(target_cls.forward)
    _full_forward = forward
    if _renamed_cache_param(target_cls.forward, _full_forward) is not None:
        # The copied stock signature hides 5.24's `cache` from patch_function: map it here or decode loses the cache.
        _full_forward = adapt_cache_kwarg(_full_forward, "past_key_values")
    def forward(self, *args, **kwargs):
        return _full_forward(self, *args, **kwargs)
    forward.__signature__ = _original_forward_signature

    patch_function(
        target_cls,
        "forward",
        forward,
        match_level="relaxed",
    )
pass
TEMPORARY_PATCHES.append(patch_MinistralAttention)


def patch_MinistralModel_forward():
    try:
        from transformers.models.ministral.modeling_ministral import MinistralModel
    except Exception as e:
        return raise_error("MinistralModel", e)

    original_forward = MinistralModel.forward
    if getattr(original_forward, "_unsloth_sliding_window_default", False):
        return
    _cache_kwarg = cache_kwarg_name(original_forward)

    def patched_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        *args,
        **kwargs,
    ):
        def _stock_kwargs():
            stock_kwargs = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )
            stock_kwargs[_cache_kwarg] = past_key_values
            return stock_kwargs

        sw = getattr(self.config, "sliding_window", None)
        has_sliding_layers = any(
            lt == "sliding_attention"
            for lt in (getattr(self.config, "layer_types", None) or [])
        )
        if sw is None and not has_sliding_layers:
            # create_sliding_window_causal_mask raises on None; the mask is unused when all layers are full_attention.
            self.config.sliding_window = getattr(
                self.config, "max_position_embeddings", 32768
            )
            try:
                return original_forward(self, *args, **_stock_kwargs())
            finally:
                self.config.sliding_window = None
        return original_forward(self, *args, **_stock_kwargs())

    patched_forward._unsloth_sliding_window_default = True
    patch_function(
        MinistralModel,
        "forward",
        patched_forward,
        match_level="relaxed",
    )
pass
TEMPORARY_PATCHES.append(patch_MinistralModel_forward)
