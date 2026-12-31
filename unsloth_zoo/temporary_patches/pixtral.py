# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import torch
import inspect
from typing import Optional, Tuple
from .common import TEMPORARY_PATCHES
from .utils import (
    patch_function,
    KWARGS_TYPE,
    raise_error,
)

def patch_PixtralAttention():
    try:
        import transformers.models.pixtral.modeling_pixtral
        from transformers.models.pixtral.modeling_pixtral import apply_rotary_pos_emb
    except Exception as e:
        return raise_error("PixtralAttention", e)

    target_cls = transformers.models.pixtral.modeling_pixtral.PixtralAttention
    # Re-running the patch must wrap the stock __init__, not our previous wrapper.
    _original_init = getattr(target_cls.__init__, "_unsloth_original_init", target_cls.__init__)

    # With kernels installed the stock __init__ takes (*args, **kwargs); patch_function checks the signature.
    def __init__(self, *args, **kwargs):
        # Run the stock __init__: transformers 5.27's forward reads the _kernel_funcs it sets.
        _original_init(self, *args, **kwargs)
        self.scale = self.head_dim**-0.5
        self.scaling = self.scale
        self.is_causal = False
    pass
    __init__._unsloth_original_init = _original_init

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        **kwargs: KWARGS_TYPE,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:

        # Transformers 4.52 still passes the block mask under FA; masked SDPA below handles it.
        if attention_mask is None and "flash" in (self.config._attn_implementation or ""):
            position_ids = kwargs.get("position_ids")
            if position_ids is not None and position_ids.shape == (hidden_states.shape[1], 2):
                # Axial (row, col) coordinates: only (0, 0) starts a new image.
                offsets = torch.arange(position_ids.shape[0], device = position_ids.device)
                starts = offsets.masked_fill(position_ids.ne(0).any(-1), 0)
                kwargs["position_ids"] = (offsets - starts.cummax(0).values).unsqueeze(0)
            elif position_ids is not None and position_ids.dim() == 1:
                # 4.57 passes flat ids (zero at each image start) that FA's packing check cannot index.
                kwargs["position_ids"] = position_ids.unsqueeze(0)
            return _original_forward(
                self, hidden_states, attention_mask = attention_mask,
                position_embeddings = position_embeddings, output_attentions = output_attentions, **kwargs,
            )

        batch_size, patches, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states   = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(batch_size, patches, self.num_heads, self.head_dim).transpose(1, 2)
        key_states   = key_states  .view(batch_size, patches, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, patches, self.num_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=0)

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask = attention_mask,
            dropout_p = self.dropout if self.training else 0.0,
            scale     = self.scale,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, patches, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    # Accept params v5 removed, but keep the original __signature__ for transformers._validate_model_kwargs.
    # Not an early return: the run after compiling picks up the compiled apply_rotary_pos_emb.
    _original_forward = getattr(target_cls.forward, "_unsloth_original_forward", target_cls.forward)
    _original_forward_signature = inspect.signature(_original_forward)
    _full_forward = forward
    def forward(self, *args, **kwargs):
        return _full_forward(self, *args, **kwargs)
    forward.__signature__ = _original_forward_signature
    forward._unsloth_original_forward = _original_forward

    patch_function(
        target_cls,
        "__init__",
        __init__,
    )

    patch_function(
        target_cls,
        "forward",
        forward,
        match_level="relaxed",
    )
pass
TEMPORARY_PATCHES.append(patch_PixtralAttention)
