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

import torch

from .common import TEMPORARY_PATCHES

__all__ = ["patch_MistralLarge4TextAttention_kv_sharing"]

# Mistral Large 4 (transformers 5.22+) KV sharing: a writer layer (store_full_length_kv) stores its latent KV in
# shared_kv_states["rope" / "nope"] and later reader layers (is_kv_shared_layer) attend to it. Under reentrant
# gradient checkpointing (HF use_reentrant = True, Unsloth's checkpointers) two things break:
# 1. A checkpointed writer runs under no_grad, so readers see KV with no graph and their gradient to the writer
#    is dropped (kept readers, and checkpointed readers' recomputes alike).
# 2. Several writers share one key, and backward recomputes layers in reverse, so a checkpointed reader's
#    recompute reads the KV of whichever writer last ran, not its own source layer.
# Readers read their source layer's KV by layer index; when it carries no graph they read leaves whose gradient
# the writer's grad-enabled recompute (which backward runs after every reader's) adds to its recomputed KV, as
# the Gemma 3n patch does.
_MISTRAL_LARGE4_ATTENTION_FORWARD = {}
_MISTRAL_LARGE4_KV_STATE = "_unsloth_kv_by_layer"


class _MistralLarge4InjectSharedKVGrad(torch.autograd.Function):
    # Identity on the attention output whose backward also sends the readers' KV gradient to the writer's KV.
    @staticmethod
    def forward(ctx, attn_output, k_pass, k_rot, grad_pass, grad_rot):
        ctx.save_for_backward(grad_pass, grad_rot)
        return attn_output.view_as(attn_output)

    @staticmethod
    def backward(ctx, grad_output):
        grad_pass, grad_rot = ctx.saved_tensors
        return grad_output, grad_pass, grad_rot, None, None
pass


def _mistral_large4_kv_state(shared):
    # Kept on the instance (UserDict), so iterating the mapping only ever sees transformers' own keys.
    state = vars(shared).get(_MISTRAL_LARGE4_KV_STATE)
    if state is None:
        state = vars(shared)[_MISTRAL_LARGE4_KV_STATE] = {"kv": {}, "leaves": {}}
    return state
pass


def _mistral_large4_attention_forward_shared_kv(self, *args, **kwargs):
    original = _MISTRAL_LARGE4_ATTENTION_FORWARD["original"]
    shared = kwargs.get("shared_kv_states")
    is_reader = getattr(self, "is_kv_shared_layer", False) is True
    is_writer = getattr(self, "store_full_length_kv", False) is True
    if shared is None or not hasattr(shared, "__dict__") or not (is_reader or is_writer):
        return original(self, *args, **kwargs)
    key = "rope" if self.use_rope else "nope"
    state = _mistral_large4_kv_state(shared)
    grad_enabled = torch.is_grad_enabled()

    if is_reader:
        source = self.config.kv_source_layers[self.layer_idx]
        stored = state["kv"].get(source)
        if stored is not None:
            if grad_enabled and not stored[0].requires_grad and not stored[1].requires_grad:
                entry = state["leaves"].get(source)
                if entry is None or entry[0] is not stored[0]:
                    entry = state["leaves"][source] = (
                        stored[0], stored[0].detach().requires_grad_(), stored[1].detach().requires_grad_(),
                    )
                stored = (entry[1], entry[2])
            shared[key] = stored
        return original(self, *args, **kwargs)

    output = original(self, *args, **kwargs)
    stored = shared.get(key)
    if stored is None:
        return output
    state["kv"][self.layer_idx] = stored
    entry = state["leaves"].pop(self.layer_idx, None)
    if entry is not None and grad_enabled and (stored[0].requires_grad or stored[1].requires_grad):
        grad_pass, grad_rot = entry[1].grad, entry[2].grad
        if grad_pass is not None or grad_rot is not None:
            grad_pass = torch.zeros_like(stored[0]) if grad_pass is None else grad_pass.to(stored[0].device, stored[0].dtype)
            grad_rot = torch.zeros_like(stored[1]) if grad_rot is None else grad_rot.to(stored[1].device, stored[1].dtype)
            attn_output = _MistralLarge4InjectSharedKVGrad.apply(output[0], stored[0], stored[1], grad_pass, grad_rot)
            output = (attn_output, *output[1:])
    return output
pass


def patch_MistralLarge4TextAttention_kv_sharing():
    try:
        import inspect
        import transformers.models.mistral_large4.modeling_mistral_large4 as modeling
        attention = modeling.MistralLarge4TextAttention
        source = inspect.getsource(attention.forward)
    except Exception:
        return
    current = attention.forward
    if getattr(current, "_unsloth_mistral_large4_kv_sharing", False):
        return
    # Only the layout this patch mirrors: KV stored and read by "rope" / "nope" in shared_kv_states.
    if 'shared_kv_states["rope" if self.use_rope else "nope"]' not in source:
        return
    # First original only: a later pass must not wrap the compiler's rebuilt forward.
    _MISTRAL_LARGE4_ATTENTION_FORWARD.setdefault("original", current)

    # Self-contained body: the compiler copies it into its own module.
    def forward(self, *args, **kwargs):
        from unsloth_zoo.temporary_patches.mistral_large4 import _mistral_large4_attention_forward_shared_kv
        return _mistral_large4_attention_forward_shared_kv(self, *args, **kwargs)
    forward._unsloth_mistral_large4_kv_sharing = True
    attention.forward = forward
pass
TEMPORARY_PATCHES.append(patch_MistralLarge4TextAttention_kv_sharing)
