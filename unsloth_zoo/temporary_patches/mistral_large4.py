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
_CHECKPOINT_FUNC = "_gradient_checkpointing_func"


class _MistralLarge4RopeCall:
    # The layer's partial with position_embeddings taken from the trailing positional inputs.
    __slots__ = ("function", "count")

    def __init__(self, function, count):
        self.function = function
        self.count = count

    def __call__(self, *args):
        split = len(args) - self.count
        return self.function(*args[:split], position_embeddings = tuple(args[split:]))

    # Read by routing replay and block swap, which look for the layer's keywords on the checkpointed function.
    @property
    def keywords(self):
        return {k: v for k, v in self.function.keywords.items() if k != "position_embeddings"}

    @property
    def _unsloth_checkpoint_module(self):
        from unsloth_zoo.gradient_checkpointing import _replayed_module
        return _replayed_module(self.function)
pass


class _MistralLarge4RopeCheckpoint(functools.partial):
    # A partial, so readers that unwrap the checkpoint function (block swap, use_reentrant probes) still see through.
    _unsloth_mistral_large4_rope = True

    def __call__(self, function, *args, **kwargs):
        rope = function.keywords.get("position_embeddings") if isinstance(function, functools.partial) else None
        if isinstance(rope, (tuple, list)) and any(torch.is_tensor(x) and x.requires_grad for x in rope):
            return super().__call__(_MistralLarge4RopeCall(function, len(rope)), *args, *rope, **kwargs)
        return super().__call__(function, *args, **kwargs)
pass


# The instance dict keeps the assigned function as is (routing replay, block swap and the CPU trainer read it there);
# attribute reads, as GradientCheckpointingLayer's forward does, get it wrapped.
def _get_mistral_large4_checkpoint_func(self):
    state = vars(self)
    if _CHECKPOINT_FUNC not in state:
        raise AttributeError(_CHECKPOINT_FUNC)
    checkpoint = state[_CHECKPOINT_FUNC]
    if not callable(checkpoint):
        return checkpoint
    wrapped = _MistralLarge4RopeCheckpoint(checkpoint)
    wrapped.__wrapped__ = checkpoint
    return wrapped
pass


def _set_mistral_large4_checkpoint_func(self, checkpoint):
    if getattr(checkpoint, "_unsloth_mistral_large4_rope", False):
        checkpoint = checkpoint.__wrapped__
    vars(self)[_CHECKPOINT_FUNC] = checkpoint
pass


def _del_mistral_large4_checkpoint_func(self):
    if _CHECKPOINT_FUNC not in vars(self):
        raise AttributeError(_CHECKPOINT_FUNC)
    del vars(self)[_CHECKPOINT_FUNC]
pass


def patch_MistralLarge4TextDecoderLayer_trainable_rope():
    try:
        import transformers.models.mistral_large4.modeling_mistral_large4 as modeling
        layer = modeling.MistralLarge4TextDecoderLayer
    except Exception:
        return
    current = layer.__dict__.get(_CHECKPOINT_FUNC)
    if isinstance(current, property) and current.fget is _get_mistral_large4_checkpoint_func:
        return
    # A property catches every read (transformers' forward, Unsloth, user code) whoever assigned the function.
    layer._gradient_checkpointing_func = property(
        _get_mistral_large4_checkpoint_func,
        _set_mistral_large4_checkpoint_func,
        _del_mistral_large4_checkpoint_func,
    )
pass
TEMPORARY_PATCHES.append(patch_MistralLarge4TextDecoderLayer_trainable_rope)
