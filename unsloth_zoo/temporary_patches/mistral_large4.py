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

import functools

import torch

from .common import TEMPORARY_PATCHES

__all__ = [
    "patch_MistralLarge4TextAttention_kv_sharing",
    "patch_MistralLarge4TextDecoderLayer_trainable_rope",
]

# Writers (store_full_length_kv) store KV that readers (is_kv_shared_layer) reuse. Under reentrant checkpointing:
# a checkpointed writer's KV has no graph (readers lose its gradient); shared keys get clobbered on reverse recompute.
_MISTRAL_LARGE4_ATTENTION_FORWARD = {}
_MISTRAL_LARGE4_KV_STATE = "_unsloth_kv_by_layer"


class _MistralLarge4InjectSharedKVGrad(torch.autograd.Function):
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
    # Instance attribute, not a key: iterating the UserDict must only show transformers' keys.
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


# transformers 5.27+ makes the rotary alpha an nn.Parameter. Every layer receives the same (cos, sin) through the
# position_embeddings keyword, which reentrant checkpointing does not detach: each layer's recompute then backprops
# into the shared rotary graph itself and the second layer fails ("backward through the graph a second time").
# Passing cos / sin as positional checkpoint inputs makes the checkpoint return their gradients instead, so the
# outer backward walks the rotary graph once with every layer's contribution, as without checkpointing.
_MISTRAL_LARGE4_CHECKPOINT_FUNC = "_unsloth_mistral_large4_checkpoint_func"


def _mistral_large4_rope_as_checkpoint_inputs(checkpoint):
    def checkpoint_rope_inputs(function, *args, **kwargs):
        rope = getattr(function, "keywords", None) or {}
        rope = rope.get("position_embeddings")
        if not isinstance(function, functools.partial) or not isinstance(rope, (tuple, list)) or not any(
            torch.is_tensor(x) and x.requires_grad for x in rope
        ):
            return checkpoint(function, *args, **kwargs)
        count = len(rope)

        def run(*inputs):
            return function(*inputs[:-count], position_embeddings = tuple(inputs[-count:]))
        return checkpoint(run, *args, *rope, **kwargs)
    checkpoint_rope_inputs._unsloth_mistral_large4_rope = True
    return checkpoint_rope_inputs
pass


def _get_mistral_large4_checkpoint_func(self):
    state = vars(self)
    if _MISTRAL_LARGE4_CHECKPOINT_FUNC not in state:
        # Set on a layer built before this patch: the property now shadows that instance entry.
        if "_gradient_checkpointing_func" not in state:
            raise AttributeError("_gradient_checkpointing_func")
        _set_mistral_large4_checkpoint_func(self, state.pop("_gradient_checkpointing_func"))
    return state[_MISTRAL_LARGE4_CHECKPOINT_FUNC]
pass


def _set_mistral_large4_checkpoint_func(self, checkpoint):
    if callable(checkpoint) and not getattr(checkpoint, "_unsloth_mistral_large4_rope", False):
        checkpoint = _mistral_large4_rope_as_checkpoint_inputs(checkpoint)
    vars(self)[_MISTRAL_LARGE4_CHECKPOINT_FUNC] = checkpoint
pass


def _del_mistral_large4_checkpoint_func(self):
    vars(self).pop(_MISTRAL_LARGE4_CHECKPOINT_FUNC, None)
pass


def patch_MistralLarge4TextDecoderLayer_trainable_rope():
    try:
        import transformers.models.mistral_large4.modeling_mistral_large4 as modeling
        layer = modeling.MistralLarge4TextDecoderLayer
    except Exception:
        return
    current = layer.__dict__.get("_gradient_checkpointing_func")
    if isinstance(current, property) and current.fget is _get_mistral_large4_checkpoint_func:
        return
    # A property catches every assignment (transformers' gradient_checkpointing_enable, Unsloth, user code).
    layer._gradient_checkpointing_func = property(
        _get_mistral_large4_checkpoint_func,
        _set_mistral_large4_checkpoint_func,
        _del_mistral_large4_checkpoint_func,
    )
pass
TEMPORARY_PATCHES.append(patch_MistralLarge4TextDecoderLayer_trainable_rope)
