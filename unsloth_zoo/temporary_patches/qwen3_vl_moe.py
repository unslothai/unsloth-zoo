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

from typing import Any, List, Optional, Tuple, Union, Dict, Set, Callable
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import inspect
from .common import (
    TEMPORARY_PATCHES,
    torch_compile,
    _torch_compile,
    get_torch_compile_options,
    UNSLOTH_ENABLE_LOGGING,
)

from .utils import (
    patch_function,
    patch_function_past_key_values,
    dedent,
    KWARGS_TYPE,
    raise_error,
    logger,
    Cache,
    process_return,
    cache_kwarg_name,
    output_cache,
)
try:
    from .moe_router_triton import fused_route_or_none as _fused_route_or_none
except Exception:
    def _fused_route_or_none(*args, **kwargs):
        return None
from .moe_utils import (
    _check_grouped_gemm_available,
    _TORCH_GROUPED_MM_AVAILABLE,
    forward_native_grouped_mm,
    _moe_uses_new_packed_expert_weights,
    forward_triton_grouped_gemm,
    forward_native_moe_loop,
    select_moe_backend,
    patch_param_wrapper_for_moe,
    _unsloth_importing,
)
from .qwen3_moe import _make_qwen_moe_lora_extractor


try:
    from .moe_utils_bnb4bit import _moe_uses_bnb4bit_expert_weights, forward_moe_backend_bnb4bit
except ImportError:
    _moe_uses_bnb4bit_expert_weights = None


def _bnb4bit_experts_forward_or_none(self, hidden_states, top_k_index, top_k_weights):
    """Packed bnb 4-bit experts are dequantized then dispatched; Triton kernels and the per-expert loop index the stack
    and cannot read a packed Params4bit; None otherwise. Packed NVFP4 / MXFP8 stacks (packed_experts.py) go to the
    grouped-GEMM forward, which decodes them in chunks, as forward_moe_backend routes them."""
    # This Unsloth Zoo code section is licensed under AGPL3
    if _moe_uses_new_packed_expert_weights(self):
        return forward_native_grouped_mm(self, hidden_states, top_k_index, top_k_weights)
    if _moe_uses_bnb4bit_expert_weights is None or not _moe_uses_bnb4bit_expert_weights(self):
        return None
    return forward_moe_backend_bnb4bit(self, hidden_states, top_k_index, top_k_weights)


def _native_experts_stack_layout(experts_class):
    """True: transformers builds gate_up_proj (E, 2I, H) (5.x); False: (E, H, 2I) (4.x); None: probe raised."""
    # This Unsloth Zoo code section is licensed under AGPL3
    try:
        from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeTextConfig
        config = Qwen3VLMoeTextConfig(
            vocab_size = 8, hidden_size = 3, intermediate_size = 4, moe_intermediate_size = 5,
            num_hidden_layers = 1, num_attention_heads = 1, num_key_value_heads = 1, head_dim = 4,
            num_experts = 2, num_experts_per_tok = 1,
        )
        with torch.device("meta"):
            shape = tuple(experts_class(config).gate_up_proj.shape)
    except Exception:
        return None
    return shape != (2, 3, 10)


def _native_experts_in_linear_layout(experts_class):
    """5.x (E, 2I, H) re-laid to (E, H, 2I); 4.x keeps saved factors as trained; unknown keeps the swap."""
    # This Unsloth Zoo code section is licensed under AGPL3
    native = _native_experts_stack_layout(experts_class)
    return True if native is None else native


def _patch_qwen3_vl_moe_model_router_logits():
    """On transformers 4.57.x Qwen3VLMoeModel.forward returns only last_hidden_state / past_key_values /
    rope_deltas and relies on its own @check_model_inputs to attach router_logits. The Unsloth compiler
    strips that decorator from the classes it rewrites, so output_router_logits=True then fails with
    "'Qwen3VLMoeModelOutputWithPast' object has no attribute 'router_logits'". The language model keeps
    its decorator and records them, so forward its router_logits when the wrapper output lacks them.
    No-op on transformers 5.x (the language model output is returned as is) and on uncompiled 4.57.x."""
    # This Unsloth Zoo code section is licensed under AGPL3
    try:
        from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeModel
    except Exception:
        return
    original_forward = Qwen3VLMoeModel.forward
    if getattr(original_forward, "_unsloth_router_logits_wrapper", False):
        return

    def forward(self, *args, **kwargs):
        language_model = getattr(self, "language_model", None)
        text_config = getattr(getattr(self, "config", None), "text_config", None)
        wants = kwargs.get("output_router_logits", None)
        if wants is None:
            wants = getattr(text_config, "output_router_logits", False)
        if not wants or language_model is None:
            return original_forward(self, *args, **kwargs)
        captured = []
        handle = language_model.register_forward_hook(lambda module, inputs, output: captured.append(output))
        try:
            outputs = original_forward(self, *args, **kwargs)
        finally:
            handle.remove()
        router_logits = getattr(captured[-1], "router_logits", None) if captured else None
        if router_logits is not None and isinstance(outputs, dict) and getattr(outputs, "router_logits", None) is None:
            outputs["router_logits"] = router_logits
        return outputs

    forward.__qualname__ = original_forward.__qualname__
    forward.__doc__ = original_forward.__doc__
    forward.__wrapped__ = original_forward
    forward._unsloth_router_logits_wrapper = True
    Qwen3VLMoeModel.forward = forward


def patch_qwen3_vl_moe():
    # This Unsloth Zoo code section is licensed under AGPL3

    # Patch ParamWrapper.forward for MoE separated LoRA
    patch_param_wrapper_for_moe()

    try:
        import transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe

        transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeTextSparseMoeBlock
    except Exception as e:
        return raise_error(
            "transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeTextSparseMoeBlock",
            e,
        )

    old_transformers = True
    try:
        import transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe

        transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeTextExperts
        old_transformers = False
    except Exception as e:
        old_transformers = True

    if old_transformers:
        # Fallback for older transformers missing the Experts class.
        @torch.compiler.disable
        def old_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            """ """
            if hidden_states.dim() == 3:
                batch_size, sequence_length, hidden_dim = hidden_states.shape
            else:
                total_tokens, hidden_dim = hidden_states.shape
                batch_size = 1
                sequence_length = total_tokens
            hidden_states = hidden_states.view(-1, hidden_dim)
            # router_logits: (batch * sequence_length, n_experts)
            router_logits = self.gate(hidden_states)

            routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
            routing_weights, selected_experts = torch.topk(
                routing_weights, self.top_k, dim=-1
            )
            if self.norm_topk_prob:
                routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
            routing_weights = routing_weights.to(hidden_states.dtype)

            final_hidden_states = torch.zeros(
                (batch_size * sequence_length, hidden_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )

            # One-hot encode selected experts into an expert mask
            expert_mask = torch.nn.functional.one_hot(
                selected_experts, num_classes=self.num_experts
            ).permute(2, 1, 0)

            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for expert_idx in expert_hit:
                expert_layer = self.experts[expert_idx]
                idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))

                current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
                current_hidden_states = (
                    expert_layer(current_state) * routing_weights[top_x, idx, None]
                )

                final_hidden_states.index_add_(
                    0, top_x, current_hidden_states.to(hidden_states.dtype)
                )
            final_hidden_states = final_hidden_states.reshape(
                batch_size, sequence_length, hidden_dim
            )
            return final_hidden_states, router_logits

        @torch_compile(dynamic=True, fullgraph=True)
        def router_forward(self, hidden_states):
            router_logits = self.gate(hidden_states)

            fused = _fused_route_or_none(router_logits, self.top_k, "softmax_topk", bool(self.norm_topk_prob))
            if fused is not None:   # UNSLOTH_MOE_FUSED_ROUTER=1
                routing_weights, selected_experts = fused
            else:
                routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
                routing_weights, selected_experts = torch.topk(
                    routing_weights, self.top_k, dim=-1
                )
                if self.norm_topk_prob:
                    routing_weights = routing_weights / routing_weights.sum(
                        dim=-1, keepdim=True
                    )
            routing_weights = routing_weights.to(hidden_states.dtype)
            router_scores = torch.zeros_like(
                router_logits, dtype=hidden_states.dtype
            ).scatter_(1, selected_experts, routing_weights)
            return router_scores, selected_experts, router_logits

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            """ """
            batch_size, sequence_length, hidden_dim = hidden_states.shape
            hidden_states = hidden_states.view(-1, hidden_dim)

            router_scores, selected_experts, router_logits = router_forward(
                self, hidden_states
            )
            final_hidden_states = torch.zeros(
                (batch_size * sequence_length, hidden_dim),
                dtype=torch.float32,
                device=hidden_states.device,
            )

            # Loop over all available experts
            for expert_idx in range(self.num_experts):
                expert_layer = self.experts[expert_idx]
                token_idx, _ = torch.where(selected_experts == expert_idx)

                current_state = hidden_states[token_idx].reshape(-1, hidden_dim)
                current_hidden_states = (
                    expert_layer(current_state)
                    * router_scores[token_idx, expert_idx, None]
                )

                final_hidden_states.index_add_(
                    0, token_idx, current_hidden_states.to(torch.float32)
                )
            final_hidden_states = final_hidden_states.reshape(
                batch_size, sequence_length, hidden_dim
            )
            return final_hidden_states.to(hidden_states.dtype), router_logits

    else:
        # ====================================================================
        # New transformers with stacked expert weights
        # ====================================================================

        # Qwen3-VL-MoE checkpoints store weights transposed for grouped_mm
        # (gate_up_proj: (E, H, 2*I); down_proj: (E, I, H)), whereas transformers
        # defines them in F.linear format. Patch __init__ to the checkpoint
        # layout so loading works and forward() can use grouped_mm directly.

        from transformers.activations import ACT2FN

        _experts_class = transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeTextExperts
        # Decided once, from transformers' own __init__ before it is replaced below: a re-patch would read ours.
        if "_unsloth_expert_lora_factors_swapped" not in _experts_class.__dict__:
            _native = _native_experts_stack_layout(_experts_class)
            _experts_class._unsloth_expert_lora_factors_swapped = True if _native is None else _native
            _experts_class._unsloth_native_stack_input_last = _native

        def patched_experts_init(self, config):
            """__init__ creating Qwen3VLMoeTextExperts weights in grouped_mm
            layout (transposed from F.linear) so checkpoint loading and
            torch._grouped_mm both work without transposition."""
            # This Unsloth Zoo code section is licensed under AGPL3

            super(
                transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeTextExperts,
                self,
            ).__init__()

            self.num_experts = config.num_experts
            self.hidden_dim = config.hidden_size
            self.intermediate_dim = config.moe_intermediate_size

            # grouped_mm layout: gate_up_proj (E, H, 2*I) for X @ W, X is (N, H)
            self.gate_up_proj = nn.Parameter(
                torch.empty(
                    self.num_experts, self.hidden_dim, 2 * self.intermediate_dim
                )
            )
            # down_proj (E, I, H) for X @ W, X is (N, I)
            self.down_proj = nn.Parameter(
                torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
            )
            self.act_fn = ACT2FN[config.hidden_act]

            # Weights already in grouped_mm format (no transpose needed)
            self._unsloth_grouped_mm_format = True

        # Patch __init__ before any model instantiation
        patch_function(
            transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeTextExperts,
            "__init__",
            patched_experts_init,
            force=True,
        )

        _qwen3_vl_lora_extractor = _make_qwen_moe_lora_extractor()
        transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeTextExperts._unsloth_lora_extractor_fn = staticmethod(_qwen3_vl_lora_extractor)
        # The flag (set above, before __init__ was replaced) makes saves rewrite the expert LoRA factors to
        # vanilla's when the storage above differs from transformers' own layout.


        def _experts_forward_for(backend):
            forward_sonic_moe = None
            if backend == "sonic_moe":
                try:
                    from .moe_utils_sonic import forward_sonic_moe
                except ImportError:
                    backend = "grouped_mm"

            if backend == "sonic_moe":

                def forward(
                    self,
                    hidden_states: torch.Tensor,
                    top_k_index: torch.Tensor,
                    top_k_weights: torch.Tensor,
                ) -> torch.Tensor:
                    """sonic-moe forward; falls back to grouped_mm where sonic does not support the weights."""
                    output = _bnb4bit_experts_forward_or_none(self, hidden_states, top_k_index, top_k_weights)
                    if output is not None:
                        return output
                    return forward_sonic_moe(
                        self, hidden_states, top_k_index, top_k_weights
                    )

            elif backend == "grouped_mm":

                def forward(
                    self,
                    hidden_states: torch.Tensor,
                    top_k_index: torch.Tensor,
                    top_k_weights: torch.Tensor,
                ) -> torch.Tensor:
                    """Native PyTorch grouped-GEMM MoE forward (torch._grouped_mm, no Triton)."""
                    return forward_native_grouped_mm(
                        self, hidden_states, top_k_index, top_k_weights
                    )

            elif backend == "unsloth_triton":

                def forward(
                    self,
                    hidden_states: torch.Tensor,
                    top_k_index: torch.Tensor,
                    top_k_weights: torch.Tensor,
                ) -> torch.Tensor:
                    """Grouped-GEMM MoE forward via Triton kernels (fused permutation, cached configs)."""
                    output = _bnb4bit_experts_forward_or_none(self, hidden_states, top_k_index, top_k_weights)
                    if output is not None:
                        return output
                    return forward_triton_grouped_gemm(
                        self, hidden_states, top_k_index, top_k_weights
                    )

            else:
                # Fallback
                @torch.compiler.disable
                def forward(
                    self,
                    hidden_states: torch.Tensor,
                    top_k_index: torch.Tensor,
                    top_k_weights: torch.Tensor,
                ) -> torch.Tensor:
                    # Same loop fallback logic as Qwen3MoeExperts
                    output = _bnb4bit_experts_forward_or_none(self, hidden_states, top_k_index, top_k_weights)
                    if output is not None:
                        return output
                    return forward_native_moe_loop(
                        self, hidden_states, top_k_index, top_k_weights
                    )
            return forward

        if _unsloth_importing():
            # A worker that picks its card after `import unsloth` would probe (and open a context on) GPU 0 here: resolve
            # on first use instead. The patch runs again at model load, which installs the resolved forward.
            _resolved = {}

            def forward(self, hidden_states, top_k_index, top_k_weights):
                backend = select_moe_backend()
                experts_forward = _resolved.get(backend)
                if experts_forward is None:
                    experts_forward = _resolved[backend] = _experts_forward_for(backend)
                return experts_forward(self, hidden_states, top_k_index, top_k_weights)
        else:
            forward = _experts_forward_for(select_moe_backend())

        # SparseMoeBlock forward not compiled due to dynamic routing
        @torch.compiler.disable
        def sparse_moe_block_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            """Qwen3VLMoeTextSparseMoeBlock forward for transformers v5+ (gate is
            Qwen3VLMoeTextTopKRouter returning normalized router_scores)."""
            # This Unsloth Zoo code section is licensed under AGPL3

            if hidden_states.dim() == 3:
                batch_size, sequence_length, hidden_dim = hidden_states.shape
            else:
                total_tokens, hidden_dim = hidden_states.shape
                batch_size = 1
                sequence_length = total_tokens

            hidden_states_reshaped = hidden_states.view(-1, hidden_dim)

            gate_output = self.gate(hidden_states_reshaped)

            router_logits = None
            if isinstance(gate_output, tuple):
                # v5: (router_logits, router_scores, router_indices)
                _, routing_weights, selected_experts = gate_output
            else:
                # 4.57.x: the gate is an nn.Linear returning logits, and the block must
                # return (hidden, router_logits): OutputRecorder(index = 1) reads them for
                # output_router_logits / the aux loss.
                router_logits = gate_output
                top_k = getattr(self.gate, "top_k", getattr(self, "top_k", 2))
                norm_topk_prob = getattr(
                    self.gate, "norm_topk_prob", getattr(self, "norm_topk_prob", True)
                )

                fused = _fused_route_or_none(router_logits, top_k, "softmax_topk", bool(norm_topk_prob))
                if fused is not None:   # UNSLOTH_MOE_FUSED_ROUTER=1
                    routing_weights, selected_experts = fused
                else:
                    routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
                    routing_weights, selected_experts = torch.topk(
                        routing_weights, top_k, dim=-1
                    )
                    if norm_topk_prob:
                        routing_weights = routing_weights / routing_weights.sum(
                            dim=-1, keepdim=True
                        )
                routing_weights = routing_weights.to(hidden_states.dtype)
            # The experts forwards above (grouped_mm, Triton, sonic, loop) skip forward_moe_backend, where
            # the checkpoint replay takes the first pass's routing: take it here (gradient_checkpointing #2479).
            try:
                from unsloth_zoo.gradient_checkpointing import moe_checkpoint_routing
            except ImportError:
                moe_checkpoint_routing = None
            if moe_checkpoint_routing is not None:
                selected_experts, routing_weights = moe_checkpoint_routing(
                    self, selected_experts, routing_weights
                )
            final_hidden_states = self.experts(
                hidden_states_reshaped, selected_experts, routing_weights
            )

            if hidden_states.dim() == 3:
                final_hidden_states = final_hidden_states.reshape(
                    batch_size, sequence_length, hidden_dim
                )
            if router_logits is not None:
                return final_hidden_states, router_logits
            return final_hidden_states

    if old_transformers:
        patch_function(
            transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeTextSparseMoeBlock,
            "forward",
            forward,
        )
    else:
        # __init__ (patched above) creates weights in grouped_mm layout matching
        # the checkpoint; forward() uses torch._grouped_mm directly. LoRA
        # extraction in moe_utils must account for this transposed layout.
        patch_function(
            transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeTextExperts,
            "forward",
            forward,
            force=True,
        )
        patch_function(
            transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeTextSparseMoeBlock,
            "forward",
            sparse_moe_block_forward,
            force=True,
        )

    _patch_qwen3_vl_moe_model_router_logits()

    # Patch Qwen3VLMoeForConditionalGeneration.forward for GRPO: when
    # UNSLOTH_RETURN_HIDDEN_STATES=1, return hidden_states instead of logits.
    try:
        from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
            Qwen3VLMoeForConditionalGeneration,
            Qwen3VLMoeCausalLMOutputWithPast,
        )

        _original_causal_lm_forward = Qwen3VLMoeForConditionalGeneration.forward
        # Temporary patches run at init, pre_compile and post_compile: wrap each class once.
        if getattr(_original_causal_lm_forward, "_unsloth_hidden_states_wrapper", False):
            return

        _cache_kwarg = cache_kwarg_name(_original_causal_lm_forward)
        _output_cache_field = "cache" if "cache" in getattr(Qwen3VLMoeCausalLMOutputWithPast, "__dataclass_fields__", {}) else "past_key_values"
        _output_has_rope_deltas = "rope_deltas" in getattr(Qwen3VLMoeCausalLMOutputWithPast, "__dataclass_fields__", {})

        def _patched_causal_lm_forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            labels=None,
            pixel_values=None,
            pixel_values_videos=None,
            image_grid_thw=None,
            video_grid_thw=None,
            cache_position=None,
            logits_to_keep=0,
            **kwargs,
        ):
            # Fold 5.24's `cache=` from **kwargs, else stock sees both names and warns every call.
            _cache = kwargs.pop("cache", None)
            if past_key_values is None:
                past_key_values = _cache
            RETURN_HIDDEN_STATES = (
                os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1"
            )

            if not RETURN_HIDDEN_STATES:
                # Normal forward pass
                return _original_causal_lm_forward(
                    self,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **{_cache_kwarg: past_key_values},
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    cache_position=cache_position,
                    logits_to_keep=logits_to_keep,
                    **kwargs,
                )

            # RETURN_HIDDEN_STATES mode: return hidden_states instead of logits
            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                position_ids=position_ids,
                attention_mask=attention_mask,
                **{_cache_kwarg: past_key_values},
                inputs_embeds=inputs_embeds,
                cache_position=cache_position,
                **kwargs,
            )

            hidden_states = outputs[0]

            # Slice hidden_states the same way logits would be sliced
            slice_indices = (
                slice(-logits_to_keep, None)
                if isinstance(logits_to_keep, int)
                else logits_to_keep
            )
            # Return hidden_states as "logits" for GRPO
            logits = hidden_states[:, slice_indices, :]

            return Qwen3VLMoeCausalLMOutputWithPast(
                loss=None,
                aux_loss=None,
                logits=logits,
                **{_output_cache_field: output_cache(outputs)},
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                **({"rope_deltas": getattr(outputs, "rope_deltas", None)} if _output_has_rope_deltas else {}),
            )

        # Preserve __qualname__ so _unsloth_get_batch_samples can detect this is
        # a ForConditionalGeneration forward and compute num_items_in_batch.
        _patched_causal_lm_forward.__qualname__ = _original_causal_lm_forward.__qualname__
        # Lets the compiler read (and fuse the loss of) the real forward, as with functools.wraps.
        _patched_causal_lm_forward.__wrapped__ = _original_causal_lm_forward
        _patched_causal_lm_forward._unsloth_hidden_states_wrapper = True
        Qwen3VLMoeForConditionalGeneration.forward = _patched_causal_lm_forward
        # unsloth's GRPO reads this marker and skips its output_hidden_states fallback, which keeps every layer's hidden states.
        Qwen3VLMoeForConditionalGeneration.__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__ = True
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(
                "Unsloth: Patched Qwen3VLMoeForConditionalGeneration.forward for GRPO hidden states."
            )
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            logger.warning(
                f"Unsloth: Could not patch Qwen3VLMoeForConditionalGeneration.forward: {e}"
            )


TEMPORARY_PATCHES.append(patch_qwen3_vl_moe)
