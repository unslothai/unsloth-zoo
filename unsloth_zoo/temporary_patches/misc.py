# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import torch
import torch.nn as nn
import inspect
import importlib
import warnings
from collections.abc import Mapping
from typing import Any, List, Optional, Tuple, Union, Dict, Set, Callable
import functools
import contextlib
# Guarded because tests load this file by path, where a two-level relative import fails with 'attempted relative import beyond top-level package'.
try:
    from unsloth_zoo.log import logger
except (ImportError, ValueError):
    import logging
    logger = logging.getLogger("unsloth_zoo.log")
from .common import TEMPORARY_PATCHES, torch_compile, _torch_compile, compile_mask_builder
from .utils import (
    patch_function,
    process_output_options,
    process_return,
    KWARGS_TYPE,
    raise_error,
    ImageInput,
    PreTokenizedInput,
    TextInput,
    Cache,
    StaticCache,
    HybridCache,
    Unpack,
    _get_unique_storage_name,
    cache_kwarg_name,
    output_cache,
)
from textwrap import dedent
import re
import os
import sys
import weakref

def patch_ministral3_config_mapping():
    # Ministral-3 VL models set text_config.model_type="ministral3", which is
    # missing from CONFIG_MAPPING; the correct config is MinistralConfig.
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        from transformers import MinistralConfig
    except Exception as e:
        return raise_error("CONFIG_MAPPING or MinistralConfig", e)

    if "ministral3" not in CONFIG_MAPPING:
        CONFIG_MAPPING.register("ministral3", MinistralConfig)
pass
TEMPORARY_PATCHES.append(patch_ministral3_config_mapping)


def patch_tokenizer_convert_added_tokens():
    # Some tokenizer_config.json files store additional_special_tokens as dicts
    # with a "content" key but no "__type": "AddedToken"; convert them to
    # AddedToken since transformers expects strings or AddedToken objects.
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase, AddedToken
    except Exception as e:
        return raise_error("PreTrainedTokenizerBase", e)

    original_convert_added_tokens = PreTrainedTokenizerBase.convert_added_tokens
    if hasattr(original_convert_added_tokens, "_unsloth_patched"):
        return

    # TRL tools= response parsers hold {"content": "text"} field dicts: converting them breaks save.
    parser_keys = ("response_template", "response_schema")

    @classmethod
    def patched_convert_added_tokens(cls, obj, save=False, add_type_field=True):
        if isinstance(obj, dict):
            # Only convert when "content" is a string (AddedToken expects str); never on save.
            if not save and "content" in obj and "__type" not in obj and isinstance(obj["content"], str):
                return AddedToken(**obj)
            if any(key in obj for key in parser_keys):
                return {
                    key: value if key in parser_keys else cls.convert_added_tokens(value, save=save, add_type_field=add_type_field)
                    for key, value in obj.items()
                }
        return original_convert_added_tokens.__func__(cls, obj, save=save, add_type_field=add_type_field)

    patched_convert_added_tokens._unsloth_patched = True
    PreTrainedTokenizerBase.convert_added_tokens = patched_convert_added_tokens
pass
TEMPORARY_PATCHES.append(patch_tokenizer_convert_added_tokens)


def patch_tokenizer_extra_special_tokens():
    # why: old transformers crash on a list extra_special_tokens; v5 accepts it,
    # so only coerce on failure (coercing v5 would drop those tokens).
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    except Exception as e:
        return raise_error("PreTrainedTokenizerBase", e)

    original_init = PreTrainedTokenizerBase.__init__
    if hasattr(original_init, "_unsloth_extra_special_tokens_patched"):
        return

    def patched_init(*args, **kwargs):
        if not isinstance(kwargs.get("extra_special_tokens"), list):
            return original_init(*args, **kwargs)
        try:
            return original_init(*args, **kwargs)
        except AttributeError as e:
            if "keys" not in str(e):
                raise
            kwargs["extra_special_tokens"] = {}
            return original_init(*args, **kwargs)

    patched_init._unsloth_extra_special_tokens_patched = True
    patched_init._unsloth_original_init = original_init
    PreTrainedTokenizerBase.__init__ = patched_init
pass
TEMPORARY_PATCHES.append(patch_tokenizer_extra_special_tokens)


def patch_merge_quantization_configs():
    # Fixes some issues with merging quantization configs
    try:
        import transformers.quantizers.auto
    except Exception as e:
        return raise_error("transformers.quantizers.auto", e)
    try:
        f = transformers.quantizers.auto.AutoHfQuantizer.merge_quantization_configs
    except Exception as e:
        return raise_error("transformers.quantizers.auto.AutoHfQuantizer.merge_quantization_configs", e)

    # Fast return if already patched
    unique_name = _get_unique_storage_name(transformers.quantizers.auto.AutoHfQuantizer, "merge_quantization_configs")
    if hasattr(transformers.quantizers.auto.AutoHfQuantizer, unique_name): return

    # Not every callable has readable source: one built by an earlier exec here,
    # or shipped only as bytecode, raises OSError, which again is neither
    # ValueError nor TypeError and so escaped into `import unsloth`.
    try:
        source = inspect.getsource(f)
    except Exception as e:
        return raise_error("merge_quantization_configs, whose source is unreadable", e)
    items = dir(transformers.quantizers.auto)

    # Fix as at 7th August 2025
    # ValueError: The model is quantized with Mxfp4Config but you are passing a NoneType config.
    # Please make sure to pass the same quantization config class to `from_pretrained` with different loading attributes.
    source = source.replace(
        "if quantization_config.__class__.__name__ != quantization_config_from_args.__class__.__name__:",
        "if quantization_config_from_args is not None and quantization_config.__class__.__name__ != quantization_config_from_args.__class__.__name__:",
    )

    # `from x import ()` is a SyntaxError, and the join below is empty whenever no name in
    # the module happens to occur in the source being rewritten. SyntaxError subclasses
    # neither ValueError nor TypeError, the two the caller in unsloth tolerates, so it
    # escapes this function and ends `import unsloth` outright. No published transformers
    # reaches it: the list is non-empty on every version from 4.49.0 to 5.17.0, 12 names on
    # 4.55.0. Kept anyway for a patched or future quantizers.auto, and cheap.
    # No dunders: `__class__.__name__` in the source imported `__name__`, renaming this module (breaks Dynamo guards).
    used = [x for x in items if not x.startswith("__") and x in source]
    if used:
        try:
            exec("from transformers.quantizers.auto import (" + ",".join(used) + ")", globals())
        except Exception as e:
            return raise_error("transformers.quantizers.auto names " + ",".join(used), e)
    source = dedent(source)
    # Remove cls if classmethod
    is_classmethod = source.startswith("@classmethod")
    source = source[source.find("def"):]
    if is_classmethod:
        matches = re.match(r"(def[\s]{1,}[^(]{1,}\()[\s]{0,}cls[\s]{0,}\,[\s]{0,}", source)
        if matches is not None:
            found, replace = matches.group(0), matches.group(1)
            source = replace + source[len(found):]
    try:
        exec(source, globals())
    except Exception as e:
        return raise_error("", e)

    # Defined by the exec(source, globals()) in the try above. Read it out of the
    # module globals rather than by name: a rewritten source that exec'd cleanly but
    # defined something else raised NameError here, straight out of a patch step
    # whose whole contract is to be silent when it cannot apply.
    merged = globals().get("merge_quantization_configs")
    if not callable(merged):
        return raise_error("merge_quantization_configs, which the rewritten source did not define")
    patch_function(transformers.quantizers.auto.AutoHfQuantizer, "merge_quantization_configs", merged)
pass
TEMPORARY_PATCHES.append(patch_merge_quantization_configs)


def _cache_as_past_key_values(kwargs):
    if "cache" in kwargs:
        cache = kwargs.pop("cache")
        if cache is not None or kwargs.get("past_key_values") is None:
            kwargs["past_key_values"] = cache
    return kwargs


def patch_CsmDepthDecoderForCausalLM_forward():
    try:
        import transformers.models.csm.modeling_csm
        from transformers.modeling_outputs import CausalLMOutputWithPast
        from transformers.loss.loss_utils import ForCausalLMLoss
    except Exception as e:
        return raise_error("CsmDepthDecoderForCausalLM.forward", e)

    target_cls = transformers.models.csm.modeling_csm.CsmDepthDecoderForCausalLM
    _model_cache_kwarg = cache_kwarg_name(transformers.models.csm.modeling_csm.CsmDepthDecoderModel.forward)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        backbone_last_hidden_state: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: KWARGS_TYPE,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        kwargs = process_output_options(self, locals(), kwargs)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            seq_len = inputs_embeds.shape[1] if inputs_embeds is not None else input_ids.shape[1]
            device = inputs_embeds.device if inputs_embeds is not None else input_ids.device
            codebook_indices = torch.arange(seq_len, device=device) + past_seen_tokens
        else:
            codebook_indices = cache_position

        if inputs_embeds is None and input_ids is not None and backbone_last_hidden_state is not None:
            # Precompute inputs_embeds so self.model skips upstream's in-place
            # first-token replacement. Zoo's GC hook can make frozen embeddings
            # leaf tensors, so detach before CopySlices carries backbone grads.
            codebook_idxs = torch.clamp(codebook_indices - 1, min=0)
            offset = codebook_idxs * self.model.vocab_size
            inputs_embeds = self.model.embed_tokens(input_ids + offset)
            if inputs_embeds.requires_grad and inputs_embeds.is_leaf:
                # Cheap detach when backbone supplies grads; clone only when the
                # GC sentinel itself must survive.
                inputs_embeds = (
                    inputs_embeds.detach()
                    if backbone_last_hidden_state.requires_grad
                    else inputs_embeds.clone()
                )
            inputs_embeds[:, 0] = backbone_last_hidden_state.to(
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
            )
            input_ids = None
            backbone_last_hidden_state = None

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids = input_ids,
            backbone_last_hidden_state = backbone_last_hidden_state,
            attention_mask = attention_mask,
            position_ids = position_ids,
            **{_model_cache_kwarg: past_key_values},
            inputs_embeds = inputs_embeds,
            use_cache = use_cache,
            # Moved outputs to kwargs since transformers 4.54.0 deletes them
            # output_attentions = output_attentions,
            # output_hidden_states = output_hidden_states,
            cache_position = cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        if isinstance(logits_to_keep, int):
            if logits_to_keep == 0:
                # skip idx 0 logits since it's for the concatenated backbone last hidden state
                slice_indices = slice(1, None)
            else:
                slice_indices = slice(-logits_to_keep, None)
        else:
            slice_indices = logits_to_keep

        logits = self.codebooks_head(
            hidden_states[:, slice_indices, :], codebook_indices[slice_indices]
        )
        logits = logits.contiguous()

        loss = None
        if labels is not None:
            shift_labels = labels[..., 1:].contiguous()
            loss = ForCausalLMLoss(
                logits=logits, labels=None, vocab_size=self.config.vocab_size, shift_labels=shift_labels, **kwargs
            )

        return process_return(CausalLMOutputWithPast, {
            "loss" : loss,
            "logits" : logits,
            "past_key_values" : output_cache(outputs),
            "hidden_states" : outputs.hidden_states,
            "attentions" : outputs.attentions,
        })
    pass

    # Wrap with (self, *args, **kwargs) so check_args_kwargs accepts removed
    # params, but copy the original signature onto the wrapper so
    # transformers._validate_model_kwargs (used by generate) still sees the
    # real named parameters like backbone_last_hidden_state.
    _original_forward_signature = inspect.signature(target_cls.forward)
    _full_forward = forward
    def forward(self, *args, **kwargs):
        return _full_forward(self, *args, **_cache_as_past_key_values(kwargs))
    forward.__signature__ = _original_forward_signature
    patch_function(target_cls, "forward", forward, match_level="relaxed")
pass
TEMPORARY_PATCHES.append(patch_CsmDepthDecoderForCausalLM_forward)


def patch_CsmDepthDecoderModel_forward():
    # transformers 5.x syncs to host (arange(past_seen_tokens), position_ids[0] == 0), blocking CUDA graph replay
    # of the depth steps. Compute the same positions on device.
    try:
        import transformers.models.csm.modeling_csm as modeling_csm
        from transformers.utils.generic import merge_with_config_defaults
        from transformers.utils.output_capturing import capture_outputs
    except Exception as e:
        return raise_error("CsmDepthDecoderModel.forward", e)
    target_cls = modeling_csm.CsmDepthDecoderModel
    if "cache_position" in inspect.signature(target_cls.forward).parameters:
        return  # transformers 4.x: positions come from generate's cache_position
    if getattr(target_cls.forward, "_unsloth_device_positions", False):
        return
    _layer_cache_kwarg = cache_kwarg_name(modeling_csm.CsmDecoderLayer.forward)
    import transformers.masking_utils as _masking_utils
    _mask_cache_kwarg = cache_kwarg_name(getattr(
        _masking_utils, "_unsloth_original_create_causal_mask", _masking_utils.create_causal_mask,
    ))
    _output_cache_field = (
        "cache" if "cache" in getattr(modeling_csm.BaseModelOutputWithPast, "__dataclass_fields__", {})
        else "past_key_values"
    )

    def forward(
        self,
        input_ids = None,
        backbone_last_hidden_state = None,
        attention_mask = None,
        position_ids = None,
        past_key_values = None,
        inputs_embeds = None,
        use_cache = None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds.")
        cache = kwargs.pop("cache", None)
        if past_key_values is None:
            past_key_values = cache
        if use_cache and past_key_values is None:
            past_key_values = modeling_csm.DynamicCache(config = self.config)
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        inputs_seq_length = inputs_embeds.shape[1] if inputs_embeds is not None else input_ids.shape[1]
        device = inputs_embeds.device if inputs_embeds is not None else input_ids.device
        # Custom position_ids ignored, as upstream.
        position_ids = torch.arange(inputs_seq_length, device = device) + past_seen_tokens

        if inputs_embeds is None:
            codebook_idxs = torch.clamp(position_ids - 1, min = 0)
            offset = codebook_idxs * self.vocab_size
            inputs_embeds = self.embed_tokens(input_ids + offset)
            if backbone_last_hidden_state is not None:
                inputs_embeds[:, 0] = backbone_last_hidden_state

        inputs_embeds = self.inputs_embeds_projector(inputs_embeds)
        causal_mask = modeling_csm.create_causal_mask(
            config = self.config,
            inputs_embeds = inputs_embeds,
            attention_mask = attention_mask,
            position_ids = position_ids,
            **{_mask_cache_kwarg: past_key_values},
        )
        hidden_states = inputs_embeds
        position_ids = position_ids.unsqueeze(0)
        position_embeddings = self.rotary_emb(hidden_states, position_ids = position_ids)
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask = causal_mask,
                position_ids = position_ids,
                **{_layer_cache_kwarg: past_key_values},
                use_cache = use_cache,
                position_embeddings = position_embeddings,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        return modeling_csm.BaseModelOutputWithPast(
            last_hidden_state = hidden_states,
            **{_output_cache_field: past_key_values if use_cache else None},
        )
    pass

    forward.__signature__ = inspect.signature(target_cls.forward)
    forward = merge_with_config_defaults(capture_outputs(forward))
    forward._unsloth_device_positions = True
    patch_function(target_cls, "forward", forward, match_level = "relaxed")
pass
TEMPORARY_PATCHES.append(patch_CsmDepthDecoderModel_forward)


def patch_CsmForConditionalGeneration_forward():
    try:
        import transformers.models.csm.modeling_csm
        from transformers.models.csm.modeling_csm import CsmOutputWithPast
        from transformers.loss.loss_utils import ForCausalLMLoss
    except Exception as e:
        return raise_error("CsmForConditionalGeneration.forward", e)

    target_cls = transformers.models.csm.modeling_csm.CsmForConditionalGeneration
    _backbone_cache_kwarg = cache_kwarg_name(transformers.models.csm.modeling_csm.CsmBackboneModel.forward)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        input_values: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        input_values_cutoffs: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: KWARGS_TYPE,
    ) -> Union[Tuple, CsmOutputWithPast]:
        kwargs = process_output_options(self, locals(), kwargs)
        depth_num_items_in_batch = kwargs.pop("_unsloth_csm_depth_num_items_in_batch", None)

        if input_ids is not None and input_ids.ndim == 2:
            merged_inputs = self._merge_input_ids_with_input_values(
                input_ids, input_values, input_values_cutoffs, labels
            )
            inputs_embeds = merged_inputs["inputs_embeds"]
            labels = merged_inputs["labels"]
            input_ids = None

        backbone_outputs = self.backbone_model(
            input_ids = input_ids,
            attention_mask = attention_mask,
            position_ids = position_ids,
            **{_backbone_cache_kwarg: past_key_values},
            inputs_embeds = inputs_embeds,
            use_cache = use_cache,
            # Moved outputs to kwargs since transformers 4.54.0 deletes them
            # output_attentions = output_attentions,
            # output_hidden_states = output_hidden_states,
            cache_position = cache_position,
            **kwargs,
        )

        backbone_hidden_states = backbone_outputs[0]
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        backbone_logits = self.lm_head(backbone_hidden_states[:, slice_indices, :])

        loss = None
        backbone_loss = None
        depth_decoder_loss = None
        depth_decoder_outputs = None
        if labels is not None:
            # select first codebook as labels for the backbone model
            backbone_labels = labels[:, :, 0]
            backbone_loss = self.loss_function(
                logits=backbone_logits, labels=backbone_labels, vocab_size=self.config.vocab_size, **kwargs
            )

            # Depth decoder trains on frames whose labels are not uniformly
            # ignore_index across the codebook dimension.
            train_mask = ~(labels[:, :, 1:] == -100).all(dim=-1)
            # No depth frames (depth_decoder_labels_ratio=0) crashes the decoder; a zero-weight dummy frame
            # keeps every rank entering it (DDP unused-param grads, FSDP / ZeRO-3 gathers).
            if not train_mask.any():
                dummy_outputs = self.depth_decoder(
                    input_ids = labels.new_zeros((1, self.config.num_codebooks)),
                    backbone_last_hidden_state = backbone_hidden_states[:1, 0],
                    use_cache = False,
                    return_dict = True,
                )
                depth_decoder_loss = dummy_outputs.logits.float().mean() * 0
            else:
                depth_decoder_input_ids = labels[train_mask][..., : self.config.num_codebooks - 1]
                # Position 0 placeholder, replaced later by backbone_last_hidden_state.
                depth_decoder_input_ids = torch.nn.functional.pad(depth_decoder_input_ids, (1, 0), value=0)

                train_idxs = train_mask.nonzero(as_tuple=True)
                backbone_last_hidden_states = backbone_hidden_states[train_idxs[0], train_idxs[1] - 1, :]
                depth_decoder_labels = labels[train_mask]

                depth_decoder_kwargs = kwargs.copy()
                # Trainer counts depth targets per GA window (loss_utils); direct callers assume every frame.
                if depth_num_items_in_batch is not None:
                    depth_decoder_kwargs["num_items_in_batch"] = depth_num_items_in_batch
                elif "num_items_in_batch" in depth_decoder_kwargs:
                    depth_decoder_kwargs["num_items_in_batch"] = depth_decoder_kwargs["num_items_in_batch"] * (self.config.num_codebooks - 1)

                depth_decoder_kwargs.pop('return_dict', None)
                # Move output_attentions/output_hidden_states (transformers 4.54 deletes them)
                depth_decoder_kwargs["output_attentions"   ] = output_attentions
                depth_decoder_kwargs["output_hidden_states"] = output_hidden_states

                depth_decoder_outputs = self.depth_decoder(
                    input_ids = depth_decoder_input_ids,
                    backbone_last_hidden_state = backbone_last_hidden_states,
                    use_cache = use_cache,
                    return_dict = True,
                    labels = depth_decoder_labels,
                    **depth_decoder_kwargs,
                )

                depth_decoder_loss = depth_decoder_outputs.loss
            loss = backbone_loss + depth_decoder_loss

        return process_return(CsmOutputWithPast, {
            "loss" : loss,
            "backbone_loss" : backbone_loss,
            "depth_decoder_loss" : depth_decoder_loss,
            "logits" : backbone_logits,
            "past_key_values" : output_cache(backbone_outputs),
            "hidden_states" : backbone_outputs.hidden_states,
            "attentions" : backbone_outputs.attentions,
            "depth_decoder_logits" : depth_decoder_outputs.logits if depth_decoder_outputs is not None else None,
            "depth_decoder_past_key_values" : output_cache(depth_decoder_outputs),
            "depth_decoder_hidden_states" : depth_decoder_outputs.hidden_states
            if depth_decoder_outputs is not None
            else None,
            "depth_decoder_attentions" : depth_decoder_outputs.attentions if depth_decoder_outputs is not None else None,
        })
    pass

    # Preserve the original signature so inspect.signature (used by
    # transformers._validate_model_kwargs) still sees the real named parameters.
    _original_forward_signature = inspect.signature(target_cls.forward)
    _full_forward = forward
    def forward(self, *args, **kwargs):
        return _full_forward(self, *args, **_cache_as_past_key_values(kwargs))
    forward.__signature__ = _original_forward_signature
    patch_function(target_cls, "forward", forward, match_level="relaxed")
pass
TEMPORARY_PATCHES.append(patch_CsmForConditionalGeneration_forward)


def _tie_csm_audio_embeddings(model):
    if not getattr(getattr(model, "config", None), "tie_codebooks_embeddings", True):
        return model
    try:
        audio_embeddings = model.backbone_model.embed_tokens.embed_audio_tokens
        depth_embeddings = model.depth_decoder.model.embed_tokens
        if audio_embeddings.weight.shape == depth_embeddings.weight.shape:
            # Keep CSM's configured codebook tie alive when tie_word_embeddings=False.
            audio_embeddings.weight = depth_embeddings.weight
    except Exception:
        pass
    return model
pass


def patch_CsmForConditionalGeneration_tie_weights():
    try:
        import transformers.models.csm.modeling_csm
    except Exception as e:
        return raise_error("CsmForConditionalGeneration.tie_weights", e)

    target_cls = transformers.models.csm.modeling_csm.CsmForConditionalGeneration
    storage_name = _get_unique_storage_name(target_cls, "tie_weights")
    if hasattr(target_cls, storage_name):
        original_tie_weights = getattr(target_cls, storage_name)
    else:
        original_tie_weights = target_cls.tie_weights
        setattr(target_cls, storage_name, original_tie_weights)
    pass

    def tie_weights(self, *args, **kwargs):
        output = original_tie_weights(self, *args, **kwargs)
        _tie_csm_audio_embeddings(self)
        return output
    pass
    try:
        tie_weights.__signature__ = inspect.signature(original_tie_weights)
    except Exception:
        pass
    target_cls.tie_weights = tie_weights
pass
TEMPORARY_PATCHES.append(patch_CsmForConditionalGeneration_tie_weights)


def _label_csm_audio_eos_tokens(input_ids, labels, audio_eos_token_id):
    if input_ids is None or labels is None or audio_eos_token_id is None:
        return labels
    try:
        eos_mask = input_ids == audio_eos_token_id
        previous_label_is_audio = labels[..., :-1] != -100
        if torch.is_tensor(labels):
            previous_label_is_audio = torch.nn.functional.pad(previous_label_is_audio, (1, 0), value=False)
        else:
            import numpy as np
            previous_label_is_audio = np.concatenate(
                [np.zeros_like(labels[..., :1], dtype=bool), previous_label_is_audio],
                axis=-1,
            )
        labels[eos_mask & previous_label_is_audio] = audio_eos_token_id
    except Exception:
        pass
    return labels
pass


def _get_csm_processor_audio_eos_token_id(processor):
    audio_eos_token_id = getattr(processor, "audio_eos_token_id", None)
    if audio_eos_token_id is not None:
        return audio_eos_token_id

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        return None

    audio_eos_token_id = getattr(tokenizer, "audio_eos_token_id", None)
    if audio_eos_token_id is not None:
        return audio_eos_token_id

    audio_eos_token = getattr(processor, "audio_eos_token", getattr(tokenizer, "audio_eos_token", "<|audio_eos|>"))
    try:
        return tokenizer.convert_tokens_to_ids(audio_eos_token)
    except Exception:
        return None
pass


def _label_csm_processor_output(processor, output):
    if not isinstance(output, Mapping) or "input_ids" not in output or "labels" not in output:
        return output
    output["labels"] = _label_csm_audio_eos_tokens(
        output.get("input_ids"),
        output.get("labels"),
        _get_csm_processor_audio_eos_token_id(processor),
    )
    return output
pass


def patch_CsmProcessor_apply_chat_template():
    try:
        import transformers.models.csm.processing_csm
    except Exception as e:
        return raise_error("CsmProcessor", e)

    target_cls = transformers.models.csm.processing_csm.CsmProcessor
    apply_storage_name = _get_unique_storage_name(target_cls, "apply_chat_template")
    if hasattr(target_cls, apply_storage_name):
        original_apply_chat_template = getattr(target_cls, apply_storage_name)
    else:
        original_apply_chat_template = target_cls.apply_chat_template
        setattr(target_cls, apply_storage_name, original_apply_chat_template)
    pass
    call_storage_name = _get_unique_storage_name(target_cls, "__call__")
    if hasattr(target_cls, call_storage_name):
        original_call = getattr(target_cls, call_storage_name)
    else:
        original_call = target_cls.__call__
        setattr(target_cls, call_storage_name, original_call)
    pass

    def apply_chat_template(self, *args, **kwargs):
        return _label_csm_processor_output(self, original_apply_chat_template(self, *args, **kwargs))
    pass

    def __call__(self, *args, **kwargs):
        return _label_csm_processor_output(self, original_call(self, *args, **kwargs))
    pass
    try:
        apply_chat_template.__signature__ = inspect.signature(original_apply_chat_template)
        __call__.__signature__ = inspect.signature(original_call)
    except Exception:
        pass
    target_cls.apply_chat_template = apply_chat_template
    target_cls.__call__ = __call__
pass
TEMPORARY_PATCHES.append(patch_CsmProcessor_apply_chat_template)


# Compiled, _ignore_causal_mask_sdpa always refuses, losing SDPA is_causal kernels; plain causal calls run eagerly instead; UNSLOTH_SKIP_CAUSAL_MASK=0 disables.
CAUSAL_MASK_SKIP_STATS = {"skipped": 0, "right_padded": 0}
_SKIP_CAUSAL_MASK_ENV = "UNSLOTH_SKIP_CAUSAL_MASK"
# Right-padded rows also skip the mask: causal attention hides the pad tail, only pad outputs change.
_SKIP_RIGHT_PADDING_MASK_ENV = "UNSLOTH_SKIP_RIGHT_PADDING_MASK"
# Any other non-None argument (or/and_mask_function, encoder_hidden_states, ...) keeps the mask.
_PLAIN_CAUSAL_MASK_ARGUMENTS = frozenset((
    "config", "inputs_embeds", "input_embeds", "attention_mask", "cache_position",
    "past_key_values", "cache", "position_ids", "layer_idx", "allow_is_causal_skip",
))


def _is_tracing_masks():
    try:
        if torch.compiler.is_compiling():
            return True
    except Exception:
        pass
    return torch.jit.is_tracing()


_LOCAL_FLEX_OVERRIDE_CACHE = [None, False]  # [(len(sys.modules), local edits) when scanned, found]
_LOCAL_ATTENTION_EDITS = [0]


def _track_local_attention_edits(AttentionInterface):
    # Count every local registration, so an interface edited after the last scan forces a rescan.
    if AttentionInterface.__dict__.get("_unsloth_tracks_local_edits", False): return
    set_item, del_item = AttentionInterface.__setitem__, AttentionInterface.__delitem__
    def __setitem__(self, key, value):
        _LOCAL_ATTENTION_EDITS[0] += 1
        return set_item(self, key, value)
    def __delitem__(self, key):
        _LOCAL_ATTENTION_EDITS[0] += 1
        return del_item(self, key)
    AttentionInterface.__setitem__ = __setitem__
    AttentionInterface.__delitem__ = __delitem__
    AttentionInterface._unsloth_tracks_local_edits = True


def _a_model_overrides_flex_locally():
    # A module's own AttentionInterface beats the global registry at dispatch; remote code included.
    import sys
    try:
        from transformers.modeling_utils import AttentionInterface
    except Exception:
        return True
    _track_local_attention_edits(AttentionInterface)
    state = (len(sys.modules), _LOCAL_ATTENTION_EDITS[0])
    if _LOCAL_FLEX_OVERRIDE_CACHE[0] == state:
        return _LOCAL_FLEX_OVERRIDE_CACHE[1]
    found = False
    for module in list(sys.modules.values()):
        # __dict__, not getattr: a getattr on a lazy transformers module imports its submodules.
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict): continue
        for value in list(namespace.values()):
            if not isinstance(value, AttentionInterface): continue
            local = getattr(value, "_local_mapping", None)
            if isinstance(local, dict) and "flex_attention" in local and \
                getattr(local["flex_attention"], "_unsloth_maskless_causal_sdpa", False) is not True:
                found = True
                break
        if found: break
    _LOCAL_FLEX_OVERRIDE_CACHE[:] = [state, found]
    return found


def _flex_routes_maskless_to_sdpa(config):
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        function = ALL_ATTENTION_FUNCTIONS["flex_attention"]
    except Exception:
        return False
    if getattr(function, "_unsloth_maskless_causal_sdpa", False) is not True:
        return False
    # The wrapper vetoes models with a layer it would keep on flex (head_dim > 256, softcap, SDPA-disabled).
    accepts = getattr(function, "_unsloth_maskless_causal_sdpa_accepts", None)
    try:
        if not callable(accepts) or accepts(config) is not True:
            return False
    except Exception:
        return False
    return not _a_model_overrides_flex_locally()


_ATTENTION_DROPOUT_NAMES = ("attention_dropout", "attn_dropout", "attn_pdrop", "attention_probs_dropout_prob")
_FLASH_SDPA_ACCEPTS_CACHE = {}


def _flash_sdpa_accepts(device, dtype, num_heads, num_kv_heads, head_dim, dropout, requires_grad):
    # Ask torch's own dispatcher: flash also rejects by arch, torch version, dropout and grad; torch 2.6 has no flash
    # past sm90, and sm86 / sm89 / sm120 refuse head_dim > 224 training with dropout.
    key = (str(device), dtype, num_heads, num_kv_heads, head_dim, dropout, requires_grad)
    accepts = _FLASH_SDPA_ACCEPTS_CACHE.get(key, None)
    if accepts is not None:
        return accepts
    try:
        # The arch checks read the current device's properties, so probe on the embeds' device.
        with torch.cuda.device(device):
            query = torch.empty((1, num_heads, 1, head_dim), device = device, dtype = dtype, requires_grad = requires_grad)
            key_value = torch.empty((1, num_kv_heads, 1, head_dim), device = device, dtype = dtype, requires_grad = requires_grad)
            try:
                params = torch.backends.cuda.SDPAParams(query, key_value, key_value, None, dropout, True, True)
            except TypeError:
                # torch < 2.5 has no enable_gqa argument, so only equal head counts can be probed.
                if num_heads != num_kv_heads:
                    raise
                params = torch.backends.cuda.SDPAParams(query, key_value, key_value, None, dropout, True)
            accepts = torch.backends.cuda.can_use_flash_attention(params, False) is True
    except Exception:
        accepts = False
    _FLASH_SDPA_ACCEPTS_CACHE[key] = accepts
    return accepts


_EFFICIENT_SDPA_ACCEPTS_CACHE = {}


def _efficient_sdpa_accepts_mha(device, dtype, num_heads, head_dim, dropout, requires_grad):
    # Accept both: transformers < 5 passes enable_gqa = True; equal head counts omit it.
    key = (str(device), dtype, num_heads, head_dim, dropout, requires_grad)
    accepts = _EFFICIENT_SDPA_ACCEPTS_CACHE.get(key, None)
    if accepts is not None:
        return accepts
    try:
        with torch.cuda.device(device):
            query = torch.empty((1, num_heads, 1, head_dim), device = device, dtype = dtype, requires_grad = requires_grad)
            accepts = torch.backends.cuda.can_use_efficient_attention(
                torch.backends.cuda.SDPAParams(query, query, query, None, dropout, True, False), False
            ) is True and torch.backends.cuda.can_use_efficient_attention(
                torch.backends.cuda.SDPAParams(query, query, query, None, dropout, True, True), False
            ) is True
    except Exception:
        accepts = False  # torch < 2.5: no enable_gqa argument, keep the mask
    _EFFICIENT_SDPA_ACCEPTS_CACHE[key] = accepts
    return accepts


def _flash_sdpa_takes_causal(config, embeds):
    """No mask: SDPA gets enable_gqa, only flash takes it; others fall to math (q x q scores)."""
    if embeds.dtype not in (torch.float16, torch.bfloat16) or not embeds.is_cuda:
        return False
    if torch.version.hip is not None or not torch.backends.cuda.flash_sdp_enabled():
        return False
    if torch.cuda.get_device_capability(embeds.device) < (8, 0):
        return False
    try:
        configs = [config] if not getattr(config, "is_heterogeneous", False) else list(config.per_layer_config)
    except Exception:
        return False
    # Training mode is unknown here, so any configured attention dropout counts.
    requires_grad = torch.is_grad_enabled()
    for layer_config in configs:
        # transformers >= 5.17 heterogeneous configs raise a RuntimeError on a global per-layer attribute.
        try:
            head_dim = getattr(layer_config, "head_dim", None)
            if not isinstance(head_dim, int):
                head_dim = layer_config.hidden_size // layer_config.num_attention_heads
            num_heads = layer_config.num_attention_heads
            num_kv_heads = getattr(layer_config, "num_key_value_heads", None)
            if num_kv_heads is None:
                num_kv_heads = num_heads
            dropout = 0.0
            for name in _ATTENTION_DROPOUT_NAMES:
                value = getattr(layer_config, name, None)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    dropout = max(dropout, float(value))
        except Exception:
            return False
        if not (0 < head_dim <= 256 and head_dim % 8 == 0):
            return False
        if not isinstance(num_heads, int) or not isinstance(num_kv_heads, int):
            return False
        if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
            return False
        if not _flash_sdpa_accepts(embeds.device, embeds.dtype, num_heads, num_kv_heads, head_dim, dropout, requires_grad):
            if num_heads != num_kv_heads or not torch.backends.cuda.mem_efficient_sdp_enabled() or \
                not _efficient_sdpa_accepts_mha(embeds.device, embeds.dtype, num_heads, head_dim, dropout, requires_grad):
                return False
    return True


_MODEL_SPANS_DEVICES = weakref.WeakKeyDictionary()


def _module_spans_devices(module):
    device_map = getattr(module, "hf_device_map", None)
    if isinstance(device_map, Mapping):
        mapped = set()
        for value in device_map.values():
            try:
                mapped.add(str(torch.device(value)))  # 0 and "cuda:0" are one device
            except (RuntimeError, TypeError, ValueError):
                if isinstance(value, int) and not isinstance(value, bool):
                    # No accelerator to resolve a bare index (CPU-only torch): accelerate's ints are CUDA.
                    mapped.add(f"cuda:{value}")
                else:
                    mapped.add(str(value))  # "disk"
        if len(mapped) > 1:
            return True
    devices = {parameter.device for parameter in module.parameters()}
    devices.update(buffer.device for buffer in module.buffers())
    return len(devices) > 1


def _calling_model_spans_devices(max_depth = 8):
    """True when the calling module spans several devices: later layers may land where flash cannot
    run, so maskless SDPA falls to math; cached per module, False if no caller."""
    frame = sys._getframe(1)
    for _ in range(max_depth):
        frame = frame.f_back
        if frame is None:
            return False
        module = frame.f_locals.get("self", None)
        if isinstance(module, nn.Module):
            break
    else:
        return False
    try:
        return _MODEL_SPANS_DEVICES[module]
    except (KeyError, TypeError):
        pass
    spans = _module_spans_devices(module)
    try:
        _MODEL_SPANS_DEVICES[module] = spans
    except TypeError:
        pass
    return spans


def _mask_built_for_plain_model(max_depth = 8):
    """A plain transformers model (unmarked) builds this mask: give it transformers' own mask."""
    from unsloth_zoo.model_marker import is_unsloth_model, model_marker_required
    if not model_marker_required() or _is_tracing_masks():
        return False
    try:
        from transformers import PreTrainedModel
    except Exception:
        return False
    frame = sys._getframe(1)
    for _ in range(max_depth):
        frame = frame.f_back
        if frame is None:
            return False
        module = frame.f_locals.get("self", None)
        if isinstance(module, nn.Module):
            return isinstance(module, PreTrainedModel) and not is_unsloth_model(module)
    return False


def _maskless_causal_arguments(signature, args, kwargs):
    """Arguments for an eager create_causal_mask call that may return None, else None.

    None means causal only under SDPA (eager applies no mask, flex wants a BlockMask).
    `is_causal` is top-left aligned, so any cache disqualifies. Padding and packed (reset)
    position_ids need the mask; all-ones masks and unreset position_ids are dropped.
    """
    # Tracing first: a fullgraph user compile must not reach anything below.
    if _is_tracing_masks():
        return None
    if os.environ.get(_SKIP_CAUSAL_MASK_ENV, "1") == "0":
        return None
    parameters = signature.parameters
    if "past_key_values" in kwargs and "cache" in parameters:
        # 5.24 factories: `cache` required, past_key_values a keyword-only deprecated alias.
        kwargs = dict(kwargs)
        kwargs.setdefault("cache", kwargs.pop("past_key_values"))
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        return None
    arguments = dict(bound.arguments)
    for name, parameter in signature.parameters.items():
        if name not in arguments:
            continue
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            arguments.update(arguments.pop(name))
        elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            if arguments.pop(name):
                return None
    for name, value in arguments.items():
        if value is not None and name not in _PLAIN_CAUSAL_MASK_ARGUMENTS:
            return None
    if arguments.get("allow_is_causal_skip", True) is not True:
        return None

    config = arguments.get("config", None)
    attn_implementation = getattr(config, "_attn_implementation", None)
    if attn_implementation == "flex_attention":
        if not _flex_routes_maskless_to_sdpa(config):
            return None
    elif attn_implementation != "sdpa":
        return None
    if getattr(config, "is_causal", True) is not True:
        return None
    if arguments.get("past_key_values", None) is not None or arguments.get("cache", None) is not None:
        return None
    embeds = arguments.get("inputs_embeds", arguments.get("input_embeds", None))
    if not isinstance(embeds, torch.Tensor) or embeds.ndim != 3:
        return None
    batch_size, q_length = embeds.shape[0], embeds.shape[1]
    if q_length < 2:
        return None

    attention_mask = arguments.get("attention_mask", None)
    if attention_mask is not None:
        if (
            not isinstance(attention_mask, torch.Tensor)
            or attention_mask.ndim != 2
            or attention_mask.is_floating_point()
            or tuple(attention_mask.shape) != (batch_size, q_length)
        ):
            return None
    position_ids = arguments.get("position_ids", None)
    if position_ids is not None:
        if (
            not isinstance(position_ids, torch.Tensor)
            or position_ids.ndim != 2
            or position_ids.shape[-1] != q_length
        ):
            return None
    right_padded = False
    if attention_mask is not None and not bool(attention_mask.all()):
        right_padding = os.environ.get(_SKIP_RIGHT_PADDING_MASK_ENV, "")
        if right_padding == "0":
            return None
        if not _flash_sdpa_takes_causal(config, embeds):
            return None
        # Only the embeddings device is checked above; an explicit =1 opts split models in too.
        if right_padding != "1" and _calling_model_spans_devices():
            return None
        # Every row starts real and stays padded after its first pad; left padding keeps the mask.
        mask = attention_mask.bool()
        if not bool(mask[:, 0].all() & (mask[:, 1:] <= mask[:, :-1]).all()):
            return None
        right_padded = True
    if position_ids is not None and not bool((position_ids.diff(dim = -1) == 1).all()):
        return None
    for name in ("attention_mask", "position_ids"):
        if name in arguments:
            arguments[name] = None
    if right_padded:
        CAUSAL_MASK_SKIP_STATS["right_padded"] += 1
    return arguments


_PACKED_FLEX_MASK_ENV = "UNSLOTH_FLEX_PACKED_MASK"
PACKED_FLEX_MASK_STATS = {"built": 0}


@functools.lru_cache(maxsize = None)
def _from_kv_blocks_takes_seq_lengths():
    try:
        from torch.nn.attention.flex_attention import BlockMask
        return "seq_lengths" in inspect.signature(BlockMask.from_kv_blocks).parameters
    except Exception:
        return False


def _is_proxy_tracing():
    try:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
        return get_proxy_mode() is not None
    except Exception:
        return False


def _starts_at_zero(cache_position):
    # int() syncs: decline under CUDA graph capture, and under tracers like make_fx that raise.
    try:
        if cache_position.is_cuda and torch.cuda.is_current_stream_capturing():
            return False
        return int(cache_position[0]) == 0
    except Exception:
        return False


def _packed_flex_causal_mask(signature, args, kwargs, masking_utils):
    if signature is None or _is_tracing_masks() or _is_proxy_tracing():
        return None
    if os.environ.get(_PACKED_FLEX_MASK_ENV, "1") == "0":
        return None
    parameters = signature.parameters
    if "past_key_values" in kwargs and "cache" in parameters:
        kwargs = dict(kwargs)
        kwargs.setdefault("cache", kwargs.pop("past_key_values"))
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        return None
    arguments = dict(bound.arguments)
    for name, parameter in parameters.items():
        if name in arguments and parameter.kind is inspect.Parameter.VAR_KEYWORD:
            arguments.update(arguments.pop(name))
        elif name in arguments and parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            if arguments.pop(name):
                return None
    for name, value in arguments.items():
        if value is not None and name not in _PLAIN_CAUSAL_MASK_ARGUMENTS:
            return None
    config = arguments.get("config", None)
    if getattr(config, "_attn_implementation", None) != "flex_attention" or getattr(config, "is_causal", True) is not True:
        return None
    if arguments.get("attention_mask", None) is not None:
        return None
    if arguments.get("past_key_values", None) is not None or arguments.get("cache", None) is not None:
        return None
    embeds = arguments.get("inputs_embeds", arguments.get("input_embeds", None))
    position_ids = arguments.get("position_ids", None)
    if not isinstance(embeds, torch.Tensor) or embeds.ndim != 3 or not isinstance(position_ids, torch.Tensor):
        return None
    batch_size, q_length = embeds.shape[0], embeds.shape[1]
    if (
        position_ids.ndim != 2 or position_ids.dtype not in (torch.int32, torch.int64) or position_ids.shape[-1] != q_length
        or position_ids.shape[0] not in (1, batch_size) or q_length < 1 or batch_size < 1
    ):
        return None
    cache_position = arguments.get("cache_position", None)
    if cache_position is not None and (
        not isinstance(cache_position, torch.Tensor) or cache_position.ndim != 1
        or cache_position.numel() != q_length or not _starts_at_zero(cache_position)
    ):   # flex reads cache_position[0] as a query offset even without a cache
        return None
    try:
        if masking_utils.ALL_MASK_ATTENTION_FUNCTIONS["flex_attention"] is not masking_utils.flex_attention_mask:
            return None
    except Exception:
        return None
    if not _from_kv_blocks_takes_seq_lengths():
        return None
    from unsloth_zoo.flex_attention.packed_mask import packed_causal_block_mask
    position_ids = position_ids.to(embeds.device).expand(batch_size, -1)
    mask = packed_causal_block_mask(position_ids)
    PACKED_FLEX_MASK_STATS["built"] += 1
    return mask


def _align_position_ids_to_embeds(args, kwargs, embeds_index, position_index):
    # transformers moves attention_mask, not position_ids, to inputs_embeds.device; a device_map split with the
    # embedding on another card then fails building the packed mask from position_ids.
    input_embeds = kwargs.get("inputs_embeds", kwargs.get("input_embeds", None))
    if input_embeds is None and embeds_index is not None and len(args) > embeds_index:
        input_embeds = args[embeds_index]
    in_args = "position_ids" not in kwargs and position_index is not None and len(args) > position_index
    position_ids = args[position_index] if in_args else kwargs.get("position_ids", None)
    if not (
        isinstance(position_ids, torch.Tensor)
        and isinstance(input_embeds, torch.Tensor)
        and position_ids.device != input_embeds.device
    ):
        return args
    position_ids = position_ids.to(input_embeds.device)
    if in_args:
        return args[:position_index] + (position_ids,) + args[position_index + 1:]
    kwargs["position_ids"] = position_ids
    return args


def _warm_mask_device_cache(cache, mask, device):
    if device not in cache:
        cache[device] = mask.to(device, non_blocking = True)


def _warm_mask_mod_devices(mask_mod, device):
    # Walk and_masks / offset closures to Unsloth's per-device mask caches.
    stack, seen = [mask_mod], set()
    while stack and len(seen) < 64:
        fn = stack.pop()
        if id(fn) in seen:
            continue
        seen.add(id(fn))
        if isinstance(fn, (tuple, list)):
            stack.extend(fn)
            continue
        warm = getattr(fn, "_unsloth_mask_to_device", None)
        if warm is not None:
            warm(device)
        for cell in getattr(fn, "__closure__", None) or ():
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if callable(value) or isinstance(value, (tuple, list)):
                stack.append(value)


def _patch_block_mask_to():
    # Inductor cannot lower a device copy inside Flex's mask subgraph, so captured masks are copied when accelerate moves the BlockMask to the next device.
    try:
        from torch.nn.attention.flex_attention import BlockMask
    except Exception:
        return
    if hasattr(BlockMask.to, "_unsloth_original_to"):
        return
    _original_to = BlockMask.to
    @functools.wraps(_original_to)
    def block_mask_to(self, device):
        moved = _original_to(self, device)
        if not torch.compiler.is_compiling() and moved.kv_num_blocks.device != self.kv_num_blocks.device:
            _warm_mask_mod_devices(self.mask_mod, moved.kv_num_blocks.device)
        return moved
    block_mask_to._unsloth_original_to = _original_to
    BlockMask.to = block_mask_to


def patch_transformers_masks():
    # No UNSLOTH_COMPILE_DISABLE early return: `_torch_compile` is already a no-op there, and the kwarg fixes still apply.
    try:
        import transformers.masking_utils as masking_utils
        import transformers.generation.utils as generation_utils
    except Exception as e:
        return raise_error("transformers.masking_utils", e)

    if hasattr(masking_utils, "__unsloth_mask_patch__"):
        return

    try:
        from torch.nn.attention.flex_attention import BlockMask
    except Exception:
        BlockMask = ()

    try:
        from torch.nn.attention.flex_attention import create_block_mask as torch_create_block_mask
    except Exception:
        torch_create_block_mask = None

    if torch_create_block_mask is not None:
        try:
            create_block_mask_parameters = inspect.signature(torch_create_block_mask).parameters
            supports_compile = "_compile" in create_block_mask_parameters
        except Exception:
            create_block_mask_parameters = None
            supports_compile = True
        if not supports_compile:
            def create_block_mask_wrapper(*args, **kwargs):
                kwargs.pop("_compile", None)
                return torch_create_block_mask(*args, **kwargs)
            masking_utils.create_block_mask = create_block_mask_wrapper
        else:
            from unsloth_zoo.flex_attention import utils as flex_utils
            if create_block_mask_parameters is not None and flex_utils.HAS_FLEX_ATTENTION and flex_utils._ONE_BLOCK_MISCOMPILE:
                compiled_create_block_mask = masking_utils.create_block_mask
                argument_names = tuple(create_block_mask_parameters)
                default_device = create_block_mask_parameters["device"].default
                # transformers asks for the compiled builder: same one-block eager rule as compiled_create_block_mask.
                @functools.wraps(compiled_create_block_mask)
                def create_block_mask_one_block(*args, **kwargs):
                    call = {**dict(zip(argument_names, args)), **kwargs}
                    if flex_utils._compile_block_mask(
                        call["B"], call["H"], call["Q_LEN"], call["KV_LEN"], call.get("BLOCK_SIZE"),
                    ):
                        return compiled_create_block_mask(*args, **kwargs)
                    call.pop("_compile", None)
                    return flex_utils._eager_create_block_mask(
                        call.pop("mask_mod"), call.pop("B"), call.pop("H"), call.pop("Q_LEN"), call.pop("KV_LEN"),
                        call.pop("device", default_device), **call,
                    )
                masking_utils.create_block_mask = create_block_mask_one_block

    original_create_causal_mask = getattr(
        masking_utils,
        "_unsloth_original_create_causal_mask",
        masking_utils.create_causal_mask,
    )
    original_create_sliding_window_causal_mask = getattr(
        masking_utils,
        "_unsloth_original_create_sliding_window_causal_mask",
        masking_utils.create_sliding_window_causal_mask,
    )

    if os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") in ("1", "partial"):
        # `_torch_compile` is `noop` here, i.e. torch.compiler.disable: a fullgraph user compile would refuse it.
        compiled_create_causal_mask = original_create_causal_mask
        compiled_create_sliding_window_causal_mask = original_create_sliding_window_causal_mask
    else:
        compiled_create_causal_mask = compile_mask_builder(original_create_causal_mask)
        compiled_create_sliding_window_causal_mask = compile_mask_builder(original_create_sliding_window_causal_mask)

    def _eager_mask_interface(args, kwargs):
        # Marked interfaces (Inkling 2 BlockMask) run eagerly; compiling around them only graph-breaks.
        config = kwargs.get("config", args[0] if args else None)
        implementation = getattr(config, "_attn_implementation", None)
        if not isinstance(implementation, str):
            return False
        try:
            mask_interface = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS[implementation]
        except Exception:
            return False
        return getattr(mask_interface, "_unsloth_eager_mask_builder", False) is True

    def wrap(f, original, prepared_mask_shortcut = True, maskless_causal = False, packed_flex = False):
        # `input_embeds` <= 5.1 vs `inputs_embeds` 5.2+ (transformers#43916); `cache_position` gone in 5.9 (#45884): read the signature, not the version.
        try:
            signature = inspect.signature(original)
            parameters = signature.parameters
        except (TypeError, ValueError):
            signature = None
            parameters = {}
        accepted = set(parameters)
        takes_var_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
        embeds_name = None
        if "inputs_embeds" in accepted and "input_embeds" not in accepted:
            embeds_name = "inputs_embeds"
        elif "input_embeds" in accepted and "inputs_embeds" not in accepted:
            embeds_name = "input_embeds"
        drop = () if takes_var_kwargs or not parameters else tuple(
            name for name in ("cache_position",) if name not in accepted
        )
        positional = [
            name for name, p in parameters.items()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        embeds_index = positional.index(embeds_name) if embeds_name in positional else None
        position_index = positional.index("position_ids") if "position_ids" in positional else None

        def return_attention_mask(*args, **kwargs):
            if embeds_name is not None:
                for other in ("input_embeds", "inputs_embeds"):
                    if other != embeds_name and other in kwargs and embeds_name not in kwargs:
                        kwargs[embeds_name] = kwargs.pop(other)
            for name in drop:
                kwargs.pop(name, None)
            if _mask_built_for_plain_model():
                return original(*args, **kwargs)
            input_embeds = kwargs.get("inputs_embeds", kwargs.get("input_embeds", None))
            if (
                prepared_mask_shortcut
                and input_embeds is not None
                and getattr(input_embeds, "requires_grad", False)
            ):
                attention_mask = kwargs.get("attention_mask", None)
                if isinstance(attention_mask, BlockMask) or (
                    isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4
                ):
                    return attention_mask
            args = _align_position_ids_to_embeds(args, kwargs, embeds_index, position_index)
            if maskless_causal and signature is not None:
                arguments = _maskless_causal_arguments(signature, args, kwargs)
                if arguments is not None:
                    config = arguments.get("config", None)
                    if getattr(config, "_attn_implementation", None) == "flex_attention":
                        # Flex always builds a BlockMask; the SDPA reroute needs None.
                        CAUSAL_MASK_SKIP_STATS["skipped"] += 1
                        return None
                    mask = original(**arguments)
                    if mask is None:
                        CAUSAL_MASK_SKIP_STATS["skipped"] += 1
                    return mask
            if packed_flex:
                mask = _packed_flex_causal_mask(signature, args, kwargs, masking_utils)
                if mask is not None:
                    return mask
            if not torch.compiler.is_compiling() and _eager_mask_interface(args, kwargs):
                return original(*args, **kwargs)
            return f(*args, **kwargs)
        # Remote code (Nemotron-Labs-Diffusion's prefill) filters its arguments by inspect.signature(create_causal_mask).
        if signature is not None:
            return_attention_mask.__signature__ = signature
        return return_attention_mask
    pass

    masking_utils._unsloth_original_create_causal_mask = original_create_causal_mask
    masking_utils._unsloth_original_create_sliding_window_causal_mask = original_create_sliding_window_causal_mask
    masking_utils.create_causal_mask = wrap(
        compiled_create_causal_mask, original_create_causal_mask, maskless_causal = True, packed_flex = True,
    )
    masking_utils.create_sliding_window_causal_mask = wrap(
        compiled_create_sliding_window_causal_mask, original_create_sliding_window_causal_mask
    )
    # Llama 4 (attention_chunk_size) routes here too; not every supported transformers has it.
    if hasattr(masking_utils, "create_chunked_causal_mask"):
        original_create_chunked_causal_mask = getattr(
            masking_utils, "_unsloth_original_create_chunked_causal_mask",
            masking_utils.create_chunked_causal_mask,
        )
        masking_utils._unsloth_original_create_chunked_causal_mask = original_create_chunked_causal_mask
        masking_utils.create_chunked_causal_mask = wrap(
            masking_utils.create_chunked_causal_mask, original_create_chunked_causal_mask
        )
    pass
    # Stash the original: a re-apply must read its signature, not the wrapper's (*args, **kwargs).
    original_create_masks_for_generate = getattr(
        masking_utils, "_unsloth_original_create_masks_for_generate",
        masking_utils.create_masks_for_generate,
    )
    masking_utils._unsloth_original_create_masks_for_generate = original_create_masks_for_generate
    # No prepared-mask shortcut: hybrid configs need the per-layer-type dict this returns.
    masking_utils.create_masks_for_generate = wrap(
        masking_utils.create_masks_for_generate,
        original_create_masks_for_generate,
        prepared_mask_shortcut = False,
    )
    generation_utils.create_masks_for_generate = masking_utils.create_masks_for_generate
    # Multi-GPU device_map flex_attention fix: offset tensors may live on a
    # different device than inner_mask runs on. Move them inside the closure
    # rather than .item() (which graph-breaks under torch.compile tracing).
    if hasattr(masking_utils, "add_offsets_to_mask_function"):
        _original_add_offsets = getattr(
            masking_utils,
            "_unsloth_original_add_offsets_to_mask_function",
            masking_utils.add_offsets_to_mask_function,
        )
        masking_utils._unsloth_original_add_offsets_to_mask_function = _original_add_offsets
        def add_offsets_wrapper(mask_function, q_offset, kv_offset):
            _q_is_tensor = isinstance(q_offset, torch.Tensor)
            _kv_is_tensor = isinstance(kv_offset, torch.Tensor)
            # transformers' ring buffer sliding cache: one offset per key.
            _kv_per_key = _kv_is_tensor and kv_offset.dim() > 0
            def inner_mask(batch_idx, head_idx, q_idx, kv_idx):
                _q_off = q_offset.to(getattr(q_idx, "device", q_offset.device), non_blocking=True) if _q_is_tensor else q_offset
                _kv_off = kv_offset.to(getattr(kv_idx, "device", kv_offset.device), non_blocking=True) if _kv_is_tensor else kv_offset
                if _kv_per_key:
                    _kv_off = _kv_off[kv_idx]
                return mask_function(batch_idx, head_idx, q_idx + _q_off, kv_idx + _kv_off)
            return inner_mask
        masking_utils.add_offsets_to_mask_function = add_offsets_wrapper

    # Multi-GPU fix: captured mask tensors may be on a different device than
    # the flex_attention vmap indices. Cache per-device copies to avoid
    # repeated cross-device transfers.
    if hasattr(masking_utils, "padding_mask_function"):
        masking_utils._unsloth_original_padding_mask_function = getattr(
            masking_utils,
            "_unsloth_original_padding_mask_function",
            masking_utils.padding_mask_function,
        )
        def padding_mask_wrapper(padding_mask):
            _cache = {padding_mask.device: padding_mask}
            def inner_mask(batch_idx, head_idx, q_idx, kv_idx):
                device = getattr(kv_idx, "device", padding_mask.device)
                pm = _cache.get(device)
                if pm is None:
                    pm = padding_mask.to(device, non_blocking=True)
                    # Flex traces mask_mod as a pure higher-order subgraph.
                    if not torch.compiler.is_compiling():
                        _cache[device] = pm
                return pm[batch_idx, kv_idx]
            inner_mask._unsloth_mask_to_device = functools.partial(_warm_mask_device_cache, _cache, padding_mask)
            return inner_mask
        masking_utils.padding_mask_function = padding_mask_wrapper

    if hasattr(masking_utils, "packed_sequence_mask_function"):
        masking_utils._unsloth_original_packed_sequence_mask_function = getattr(
            masking_utils,
            "_unsloth_original_packed_sequence_mask_function",
            masking_utils.packed_sequence_mask_function,
        )
        def packed_sequence_mask_wrapper(packed_sequence_mask):
            _cache = {packed_sequence_mask.device: packed_sequence_mask}
            def inner_mask(batch_idx, head_idx, q_idx, kv_idx):
                device = getattr(q_idx, "device", packed_sequence_mask.device)
                pm = _cache.get(device)
                if pm is None:
                    pm = packed_sequence_mask.to(device, non_blocking=True)
                    if not torch.compiler.is_compiling():
                        _cache[device] = pm
                return pm[batch_idx, q_idx] == pm[batch_idx, kv_idx]
            inner_mask._unsloth_mask_to_device = functools.partial(_warm_mask_device_cache, _cache, packed_sequence_mask)
            return inner_mask
        masking_utils.packed_sequence_mask_function = packed_sequence_mask_wrapper

    # 5.2x indexes position_ids inside Flex's mask_mod: a BlockMask moved to the next card needs a copy there.
    if hasattr(masking_utils, "remap_positions_for_packed_sequence"):
        masking_utils._unsloth_original_remap_positions_for_packed_sequence = getattr(
            masking_utils,
            "_unsloth_original_remap_positions_for_packed_sequence",
            masking_utils.remap_positions_for_packed_sequence,
        )
        def remap_positions_wrapper(mask_function, position_ids):
            _cache = {position_ids.device: position_ids}
            def inner_mask(batch_idx, head_idx, q_idx, kv_idx):
                device = getattr(q_idx, "device", position_ids.device)
                pi = _cache.get(device)
                if pi is None:
                    pi = position_ids.to(device, non_blocking=True)
                    if not torch.compiler.is_compiling():
                        _cache[device] = pi
                return mask_function(batch_idx, head_idx, pi[batch_idx, q_idx], pi[batch_idx, kv_idx])
            inner_mask._unsloth_mask_to_device = functools.partial(_warm_mask_device_cache, _cache, position_ids)
            return inner_mask
        masking_utils.remap_positions_for_packed_sequence = remap_positions_wrapper

    _patch_block_mask_to()

    masking_utils.__unsloth_mask_patch__ = True
pass
TEMPORARY_PATCHES.append(patch_transformers_masks)


def patch_flex_mask_keeps_padding_mask_mod():
    # flex_attention_mask drops the padding mask_mod for an unpadded batch and leaves its length
    # static; dynamo guards on the BlockMask closures, so compiled blocks recompiled mid-run
    # (tiny Gemma-3 vision). Training always adds it, length dynamic (same BlockMask values).
    try:
        from transformers import masking_utils
        from unsloth_zoo.utils import Version
    except Exception:
        return
    # torch < 2.6 builds block masks past kv_length: it needs transformers' own block-size padding.
    if Version(torch.__version__) < Version("2.6.0"):
        return
    original = getattr(masking_utils, "flex_attention_mask", None)
    if original is None or getattr(original, "_unsloth_keeps_padding", False):
        return
    needed = ("and_masks", "padding_mask_function", "prepare_padding_mask")
    if not all(hasattr(masking_utils, name) for name in needed):
        return
    try:
        signature = inspect.signature(original)
    except Exception:
        return
    # transformers 5.x mask API (q_length); 4.x is untested here.
    if not {"attention_mask", "mask_function", "kv_length", "q_length"} <= signature.parameters.keys():
        return

    from unsloth_zoo import rocm_flex_static
    rocm_static = rocm_flex_static.rocm_flex_static_enabled()

    @functools.wraps(original)
    def flex_attention_mask(*args, **kwargs):
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            return original(*args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        mask = arguments["attention_mask"]
        if (
            isinstance(mask, torch.Tensor)
            and mask.dim() == 2
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            padding = masking_utils.prepare_padding_mask(
                mask, arguments["kv_length"], arguments.get("kv_offset", 0)
            )
            # ROCm: a symbolic padding width would reach the static flex graph (see the patch below).
            if not (rocm_static and rocm_flex_static._affected_device(padding.device)):
                torch._dynamo.maybe_mark_dynamic(padding, 1)
            arguments["mask_function"] = masking_utils.and_masks(
                arguments["mask_function"], masking_utils.padding_mask_function(padding)
            )
            arguments["attention_mask"] = None
        return original(*bound.args, **bound.kwargs)

    flex_attention_mask._unsloth_keeps_padding = True
    masking_utils.flex_attention_mask = flex_attention_mask
    interface = getattr(masking_utils, "ALL_MASK_ATTENTION_FUNCTIONS", None)
    if interface is not None:
        try:
            interface.register("flex_attention", flex_attention_mask)
        except Exception:
            pass
pass
TEMPORARY_PATCHES.append(patch_flex_mask_keeps_padding_mask_mod)


def patch_flex_attention_static_shapes_on_rocm():
    # ROCm: transformers compiles flex_attention once with automatic dynamic shapes, so the first call at a new
    # sequence length recompiles it with a symbolic length. On gfx1151 (torch 2.11, ROCm 7.13 / 7.14) that kernel
    # returns inf / NaN gradients (tiny Gemma-3 trained at 24 tokens after a 32 token step), while a static compile
    # per length and eager flex are both correct. Calls whose backward will run on a ROCm GPU get a static compile;
    # inside an enclosing graph their Q / K / V sequence lengths are specialized (the batch stays symbolic). No-grad
    # calls (decode) keep transformers' compile. The module globals that compile_friendly_flex_attention resolves per
    # call are patched (the class's __call__ and flex_attention), so a helper imported before this patch (Doge) is
    # covered, and the helper itself, with its compiler boundary and any saved-attention wrapper, stays in place.
    from unsloth_zoo.rocm_flex_static import (
        rocm_flex_static_enabled, needs_static_flex, specialize_flex_shapes, compile_static_flex,
        _without_dynamic_marks, _note_static_call, _check_comptime,
    )
    if not rocm_flex_static_enabled():
        return
    try:
        import transformers.integrations.flex_attention as flex_module
    except Exception:
        return
    raw_flex = getattr(flex_module, "flex_attention", None)
    wrapped = getattr(flex_module, "WrappedFlexAttention", None)
    helper = getattr(flex_module, "compile_friendly_flex_attention", None)
    if raw_flex is None or wrapped is None or helper is None:
        return
    if getattr(raw_flex, "_unsloth_rocm_static", False):
        return
    try:
        parameters = list(inspect.signature(helper).parameters)
        stock_call = wrapped.__call__
    except Exception:
        return
    if parameters[:4] != ["query", "key", "value", "training"]:
        return

    def rocm_static_flex_attention(query, key, value, **kwargs):
        # Its own code object: static graphs do not use up the recompile budget of transformers' compile.
        return raw_flex(query, key, value, **kwargs)
    static = {}

    @functools.wraps(stock_call)
    def __call__(self):
        stock = stock_call(self)
        training = bool(getattr(self, "training", False))

        def flex_attention_call(query, key, value, **kwargs):
            if needs_static_flex(query, key, value):
                function = static.get(training)
                if function is None:
                    function = static[training] = compile_static_flex(rocm_static_flex_attention, training)
                query, key, value = map(_without_dynamic_marks, (query, key, value))
                _note_static_call()
                return function(query, key, value, **kwargs)
            return stock(query, key, value, **kwargs)
        return flex_attention_call

    @functools.wraps(raw_flex)
    def flex_attention(query, key, value, *args, **kwargs):
        # compile_friendly_flex_attention calls this directly inside a graph.
        if torch.compiler.is_compiling() and needs_static_flex(query, key, value):
            specialize_flex_shapes(query, key, value)
        return raw_flex(query, key, value, *args, **kwargs)

    _check_comptime()
    flex_attention._unsloth_rocm_static = True
    __call__._unsloth_rocm_static = True
    wrapped.__call__ = __call__
    flex_module.flex_attention = flex_attention
pass
TEMPORARY_PATCHES.append(patch_flex_attention_static_shapes_on_rocm)


def patch_sdpa_bool_causal_mask():
    """Fix unslothai/unsloth#4906: inf grad_norm on Qwen3.5 at seq_len > 65536.

    Upstream bug pytorch/pytorch#162588: Cutlass SDPA returns garbage gradients
    on bool causal masks at seq_len >= 2**16 (bf16, head_dim=256, no flash-attn).
    Drop pure causal bool masks (is_causal=True); convert non-pure bool masks to
    float additive bias. Skipped below 2**16 where the bug cannot fire.
    """
    # No UNSLOTH_COMPILE_DISABLE early return: a correctness fix that compiles nothing.
    try:
        import transformers.integrations.sdpa_attention as sdpa_mod
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception as e:
        return raise_error("transformers.integrations.sdpa_attention", e)

    current = getattr(sdpa_mod, "sdpa_attention_forward", None)
    if current is None:
        return
    if getattr(current, "__unsloth_bool_causal_mask_fix__", False):
        return  # already installed

    _orig = current

    def sdpa_attention_forward_unsloth(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout = 0.0,
        scaling = None,
        is_causal = None,
        **kwargs,
    ):
        # Moonshine's is_causal is a SymBool under dynamic shapes, which SDPA rejects; bool() still breaks, a branch guards.
        if is_causal is not None:
            is_causal = True if is_causal else False
        m = attention_mask

        # Below 2**16 the Cutlass bool-mask overflow (pytorch/pytorch#162588)
        # cannot fire, so skip the wrapper. The pure-causal rewrite picks a
        # heavier SDPA backend (~2.5 GB on Gemma4-31B LoRA SFT, 8192 seq_len).
        _q_len = query.shape[2] if query.dim() >= 3 else 0
        _mask_key_len = m.shape[-1] if isinstance(m, torch.Tensor) and m.dim() >= 1 else 0
        if _q_len < 65536 and _mask_key_len < 65536:
            return _orig(
                module, query, key, value, attention_mask,
                dropout = dropout, scaling = scaling, is_causal = is_causal,
                **kwargs,
            )

        # Non-causal modules (BERT, SigLIP) keep their masks; explicit param wins.
        resolved_is_causal = (
            is_causal if is_causal is not None
            else getattr(module, "is_causal", True)
        )
        if not resolved_is_causal:
            return _orig(
                module, query, key, value, attention_mask,
                dropout = dropout, scaling = scaling, is_causal = is_causal,
                **kwargs,
            )

        # Sliding-window layers (Gemma2, Mistral, Qwen2/3) keep windowed masks.
        if kwargs.get("sliding_window", None) is not None:
            return _orig(
                module, query, key, value, attention_mask,
                dropout = dropout, scaling = scaling, is_causal = is_causal,
                **kwargs,
            )

        # Hybrid models (Qwen3.5) may pass a dict keyed by layer type.
        if isinstance(m, dict):
            layer_type = getattr(module, "layer_type", None)
            if layer_type not in m:
                return _orig(
                    module, query, key, value, attention_mask,
                    dropout = dropout, scaling = scaling, is_causal = is_causal,
                    **kwargs,
                )
            m = m[layer_type]

        # Only intercept 4D bool self-attn masks (not cross-attn or kv-cache decode).
        if not (
            isinstance(m, torch.Tensor)
            and m.dtype == torch.bool
            and m.dim() == 4
            and m.shape[-1] == m.shape[-2]
            and m.shape[-1] == query.shape[2]
        ):
            return _orig(
                module, query, key, value, attention_mask,
                dropout = dropout, scaling = scaling, is_causal = is_causal,
                **kwargs,
            )

        # Pure lower-triangular check via two O(1) probes: upper-tri False and
        # last row sees first col. Packed/padded masks fail the second.
        S = m.shape[-1]
        is_pure_causal = (
            (S < 2)
            or (
                not m[0, 0, 0, 1].item()
                and m[0, 0, S - 1, 0].item()
            )
        )

        if is_pure_causal:
            # Drop mask, use native is_causal path (avoids Cutlass >65536 bug, faster).
            return _orig(
                module, query, key, value, None,
                dropout = dropout, scaling = scaling, is_causal = True,
                **kwargs,
            )

        # Non-pure bool mask: convert to float additive bias so SDPA dispatches
        # to the working (non-bool) kernel.
        m_float = torch.where(m, 0.0, torch.finfo(query.dtype).min).to(query.dtype)
        return _orig(
            module, query, key, value, m_float,
            dropout = dropout, scaling = scaling, is_causal = False,
            **kwargs,
        )

    sdpa_attention_forward_unsloth.__unsloth_bool_causal_mask_fix__ = True
    sdpa_mod.sdpa_attention_forward = sdpa_attention_forward_unsloth
    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_attention_forward_unsloth
pass
TEMPORARY_PATCHES.append(patch_sdpa_bool_causal_mask)


def patch_modernbert_attention_mask():
    """Fix ModernBERT attn_bias stride alignment for the SDPA backward pass.

    _prepare_4d_attention_mask uses .expand(), giving non-contiguous strides,
    but the compiled SDPA backward kernel needs strides that are multiples of 4.
    Patch _update_attention_mask to return contiguous masks before they enter
    torch.compile regions so the inductor backward graph uses aligned strides.
    """
    try:
        import transformers.models.modernbert.modeling_modernbert as modernbert_module
    except Exception:
        return  # ModernBERT not available, skip

    ModernBertModel = getattr(modernbert_module, "ModernBertModel", None)
    if ModernBertModel is None:
        return

    original_update = getattr(ModernBertModel, "_update_attention_mask", None)
    if original_update is None:
        return

    def _update_attention_mask_contiguous(self, attention_mask, output_attentions=False):
        global_attention_mask, sliding_window_mask = original_update(self, attention_mask, output_attentions=output_attentions)
        # Make masks contiguous so SDPA backward gets multiple-of-4 strides.
        if global_attention_mask is not None and not global_attention_mask.is_contiguous():
            global_attention_mask = global_attention_mask.contiguous()
        if sliding_window_mask is not None and not sliding_window_mask.is_contiguous():
            sliding_window_mask = sliding_window_mask.contiguous()
        return global_attention_mask, sliding_window_mask

    ModernBertModel._update_attention_mask = _update_attention_mask_contiguous
pass
TEMPORARY_PATCHES.append(patch_modernbert_attention_mask)


def patch_CsmForConditionalGeneration_merge():
    try:
        import transformers.models.csm.modeling_csm
    except Exception as e:
        return raise_error("CsmForConditionalGeneration._merge_input_ids_with_input_values", e)

    def _merge_input_ids_with_input_values(
        self,
        input_ids: Optional[torch.Tensor] = None,
        input_values: Optional[torch.Tensor] = None,
        input_values_cutoffs: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Merge input_ids and input_values into a single inputs_embeds tensor.

        Runs the codec model on input_values to get codebook tokens, embeds and
        positions them, and (if labels are given) expands labels to codebook
        dimensions. input_values_cutoffs are per-batch cutoffs padded with -1.
        """
        inputs_embeds = self.embed_text_tokens(input_ids)

        if input_values is not None:
            # infer input_values_mask
            input_values_cutoffs = torch.nn.functional.pad(input_values_cutoffs, (1, 0))
            audio_lengths = input_values_cutoffs[input_values_cutoffs >= 0].diff()
            audio_lengths = audio_lengths[audio_lengths > 0]
            input_values_mask = torch.arange(input_values_cutoffs.max(), device=input_values.device).expand(
                len(audio_lengths), -1
            )
            input_values_mask = input_values_mask < audio_lengths.unsqueeze(1)

            # =======================================
            # TODO: @eustlb, this should be batched !!!
            # but requires making sure batched inference of the codec model works as intended
            frame_size = getattr(getattr(self.codec_model, "config", None), "frame_size", None)
            with torch.no_grad():
                audio_tokens_list = []
                for batch_input_values, batch_input_values_cutoffs in zip(input_values, input_values_cutoffs):
                    batch_input_values_cutoffs = batch_input_values_cutoffs[batch_input_values_cutoffs >= 0]
                    for i in range(batch_input_values_cutoffs.shape[0] - 1):
                        start_idx = batch_input_values_cutoffs[i]
                        end_idx = batch_input_values_cutoffs[i + 1]
                        audio_batch = batch_input_values[..., start_idx:end_idx]
                        # Whole frames like kyutai's encoder (CSM's labels); HF Mimi pads per conv and moves the last frame (#19438).
                        if frame_size:
                            audio_batch = torch.nn.functional.pad(audio_batch, (0, -audio_batch.shape[-1] % frame_size))
                        codec_outputs = self.codec_model.encode(audio_batch.unsqueeze(0))
                        codebook_ids = codec_outputs.audio_codes.transpose(1, -1)
                        audio_tokens_list.append(codebook_ids[0])

                max_audio_frames = max(el.shape[0] for el in audio_tokens_list)
                batched_audio_token_ids = torch.stack(
                    [torch.nn.functional.pad(el, (0, 0, 0, max_audio_frames - el.shape[0])) for el in audio_tokens_list]
                )
                audio_codes_mask = self.codec_model.get_audio_codes_mask(input_values_mask)
            # =======================================
            audio_token_id = self.config.audio_token_id
            audio_token_mask = input_ids == audio_token_id

            audio_embeds = self.backbone_model.embed_tokens(batched_audio_token_ids)
            inputs_embeds[audio_token_mask] = audio_embeds[audio_codes_mask]

            # same for the audio eos token
            audio_eos_frame_ids = (
                torch.ones((1, 1, self.config.num_codebooks), device=input_ids.device, dtype=torch.long)
                * self.config.codebook_eos_token_id
            )
            audio_eos_embeds = self.backbone_model.embed_tokens(audio_eos_frame_ids).squeeze(1)

            audio_eos_token_mask = input_ids == self.config.audio_eos_token_id
            inputs_embeds[audio_eos_token_mask] = audio_eos_embeds.repeat(audio_eos_token_mask.sum(), 1)

            # if the labels are provided, we need to expand the labels to (batch_size, seq_length, num_codebooks)
            if labels is not None:
                labels_expanded = labels.unsqueeze(-1).repeat(1, 1, self.config.num_codebooks)
                labels_expanded[audio_token_mask] = batched_audio_token_ids[audio_codes_mask]
                labels_expanded[audio_eos_token_mask] = audio_eos_frame_ids
                # mask depth decoder
                depth_decoder_ignore_frames_idxs = (labels == -101).nonzero(as_tuple=True)
                labels_expanded[depth_decoder_ignore_frames_idxs[0], depth_decoder_ignore_frames_idxs[1], 1:] = -100
                labels = labels_expanded

        return {"inputs_embeds": inputs_embeds, "labels": labels}
    pass
    patch_function(transformers.models.csm.modeling_csm.CsmForConditionalGeneration, "_merge_input_ids_with_input_values", _merge_input_ids_with_input_values)
pass
TEMPORARY_PATCHES.append(patch_CsmForConditionalGeneration_merge)


def patch_causal_conv1d_cuda_probe():
    """Probe causal_conv1d CUDA kernels and force the slow path if broken.

    On unsupported compute capabilities (e.g. sm_100 on B200), import succeeds
    but calling causal_conv1d_fn(...) fails with "no kernel image is available".
    A tiny startup forward pass detects this, then nullifies
    causal_conv1d_fn/causal_conv1d_update so Mamba-family models fall back to
    their pure-PyTorch slow paths.
    """
    try:
        import causal_conv1d
        from causal_conv1d import causal_conv1d_fn
        from causal_conv1d import causal_conv1d_update
    except ImportError:
        return  # Package not installed, transformers already handles this
    pass

    if causal_conv1d_fn is None:
        return  # Already nullified
    pass

    if not torch.cuda.is_available():
        return
    pass

    # Probe: try a tiny CUDA forward pass
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        x = torch.randn(1, 4, 8, device=device, dtype=torch.float16)
        w = torch.randn(4, 4, device=device, dtype=torch.float16)
        b = torch.zeros(4, device=device, dtype=torch.float16)
        _ = causal_conv1d_fn(x, w, b, activation="silu")
        del x, w, b
        return  # CUDA kernels work fine
    except Exception:
        pass  # Fall through to disable
    pass

    print(
        "Unsloth: causal_conv1d CUDA kernels not compatible with this GPU. "
        "Using PyTorch slow path for Mamba models."
    )

    import sys

    # 1. Nullify the package exports themselves
    for mod_name in ("causal_conv1d", "causal_conv1d.causal_conv1d_interface"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            if hasattr(mod, "causal_conv1d_fn"):
                mod.causal_conv1d_fn = None
            if hasattr(mod, "causal_conv1d_update"):
                mod.causal_conv1d_update = None
        pass
    pass

    # 2. Patch is_causal_conv1d_available to return False
    try:
        import transformers.utils.import_utils
        transformers.utils.import_utils.is_causal_conv1d_available = lambda: False
    except Exception:
        pass
    pass

    # 3. Scan loaded modules and nullify broken causal_conv1d references. Uses
    #    identity checks (is) against the originals so vllm's independent
    #    Triton-based causal_conv1d_fn/update is left untouched.
    _original_fn = causal_conv1d_fn
    _original_update = causal_conv1d_update

    def _disabled_lazy_load():
        return (None, None)
    pass

    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        # Only nullify references that point to the causal_conv1d package's functions
        touched = False
        if getattr(mod, "causal_conv1d_fn", None) is _original_fn:
            mod.causal_conv1d_fn = None
            touched = True
        if getattr(mod, "causal_conv1d_update", None) is _original_update:
            mod.causal_conv1d_update = None
            touched = True
        # is_fast_path_available = all((causal_conv1d_fn, ...)) -- must be False
        # Only touch it on modules where we just nullified causal_conv1d refs
        if touched and getattr(mod, "is_fast_path_available", False):
            mod.is_fast_path_available = False
        # Replace lazy load stubs (Pattern B: mamba, falcon_mamba)
        if hasattr(mod, "_lazy_load_causal_conv1d"):
            mod._lazy_load_causal_conv1d = _disabled_lazy_load
        if hasattr(mod, "_causal_conv1d_cache"):
            mod._causal_conv1d_cache = (None, None)
pass
TEMPORARY_PATCHES.append(patch_causal_conv1d_cuda_probe)


# Kaggle T4 (mamba_ssm 2.3.1): Triton 3.2 fails (map::at) and 3.3 fails (PassManager::run failed), 3.4-3.6 train; V100
# (sm_70) on Triton 3.6 trains Granite-4.0-H and Falcon-H1 with matching losses (unsloth-zoo 2090).
_MAMBA_SM75_MIN_TRITON = (3, 4)


def _weakest_cuda_capability():
    """Lowest capability across visible GPUs: a model can be split over all of them."""
    count = torch.cuda.device_count() if hasattr(torch.cuda, "device_count") else 1
    return min(tuple(torch.cuda.get_device_capability(i)) for i in range(max(count, 1)))
pass


def _mamba_ssm_fast_path_blocker(capability):
    """None if mamba_ssm's Triton kernels can run, else why. UNSLOTH_MAMBA_PRE_AMPERE_FAST=1/0 forces it below sm_80."""
    if tuple(capability) >= (8, 0):
        return None
    major, minor = capability
    forced = os.environ.get("UNSLOTH_MAMBA_PRE_AMPERE_FAST", "").strip()
    if forced == "1":
        return None
    if forced == "0":
        return "UNSLOTH_MAMBA_PRE_AMPERE_FAST=0 is set"
    if tuple(capability) < (7, 0):
        return f"they need compute capability 7.0+ (this GPU is {major}.{minor})"
    try:
        import re as _re
        import triton
        _match = _re.match(r"(\d+)\.(\d+)", triton.__version__)
        version = (int(_match.group(1)), int(_match.group(2))) if _match else None
    except Exception:
        version = None
    if version is None or version < _MAMBA_SM75_MIN_TRITON:
        found = "is missing" if version is None else f"is {triton.__version__}"
        return (
            f"on compute capability {major}.{minor} they need Triton "
            f"{'.'.join(map(str, _MAMBA_SM75_MIN_TRITON))}+ (torch 2.8+), "
            f"and Triton {found}"
        )
    return None
pass


def _single_mamba_ssm_autotune_config(extra_packages = ()):
    """Keep one autotune config per mamba_ssm kernel (and per kernel in `extra_packages`): compiling all configs takes
    minutes on a T4; keeps the config mamba_ssm's deterministic mode picks (least shared memory)."""
    import sys
    try:
        from triton.runtime.autotuner import Autotuner
    except Exception:
        return 0
    def _cost(config):
        cost = getattr(config, "num_stages", 1) or 1
        for key, value in getattr(config, "kwargs", {}).items():
            if key.startswith("BLOCK_SIZE_"):
                cost *= value
        return cost
    prefixes = ("mamba_ssm.ops.triton.",) + tuple(f"{p}." for p in extra_packages)
    pruned = 0
    for name, module in list(sys.modules.items()):
        if module is None or not (name.startswith(prefixes) or name in extra_packages):
            continue
        for obj in list(module.__dict__.values()):
            if isinstance(obj, Autotuner) and len(getattr(obj, "configs", ())) > 1:
                try:
                    obj.configs = [min(obj.configs, key = _cost)]
                    pruned += 1
                except Exception:
                    pass
    return pruned
pass


def _retrim_mamba_ssm_autotune():
    """Re-trim after fix_mamba_ssm_float32 reloads ssd_chunk_scan (trust_remote_code has no later pass)."""
    try:
        if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
            return 0
        capability = _weakest_cuda_capability()
        if capability >= (8, 0) or _mamba_ssm_fast_path_blocker(capability) is not None:
            return 0
        return _single_mamba_ssm_autotune_config()
    except Exception:
        return 0
pass


def _resolves_to_mamba_ssm(fn):
    """Whether a transformers 5.15+ `use_kernel_func_from_hub_with_fallback` function is bound to a mamba_ssm callable."""
    _stack, _seen = [(fn, 0)], set()
    while _stack:
        _g, _depth = _stack.pop()
        if id(_g) in _seen or _depth > 6:
            continue
        _seen.add(id(_g))
        _inner = [getattr(_g, "__wrapped__", None), getattr(_g, "__func__", None)]
        if isinstance(_g, torch.nn.Module):
            # transformers 5.26+ requires `kernels`, which wraps these functions in a Func module.
            _inner.append(getattr(type(_g), "forward", None))
        for _cell in (getattr(_g, "__closure__", None) or ()):
            try:
                _inner.append(_cell.cell_contents)
            except ValueError:
                pass
        for _c in _inner:
            if not callable(_c):
                continue
            if str(getattr(_c, "__module__", None) or "").startswith("mamba_ssm"):
                return True
            _stack.append((_c, _depth + 1))
    return False
pass


def _hub_func_factory_patched(factory, flag):
    """Whether `flag` is set anywhere along the `__wrapped__` chain of Unsloth's factory wrappers."""
    for _ in range(8):
        if factory is None:
            return False
        if getattr(factory, flag, False):
            return True
        factory = getattr(factory, "__wrapped__", None)
    return False
pass


def _bind_mamba_ssm_to_torch_reference():
    """Make transformers 5.15+ take the PyTorch reference for every mamba_ssm function.

    Those versions bind mamba_ssm in `use_kernel_func_from_hub_with_fallback`
    when the modeling module is imported, asking neither `is_mamba_ssm_available`
    nor `lazy_load_kernel`, so steps 0 and 1 of the guard never reach them.
    """
    import sys
    try:
        import transformers.integrations as _integrations
        from transformers.integrations import hub_kernels as _hk
    except Exception:
        return
    _original = getattr(_hk, "use_kernel_func_from_hub_with_fallback", None)
    if _original is None:
        return  # transformers < 5.15: gated by is_fast_path_available instead

    def _refuse_packed_calls(torch_function, func_name):
        # The reference cannot keep packed sequences apart (seq_idx is ignored): refuse them, as transformers 5.22+ does.
        @functools.wraps(torch_function)
        def reference(*args, **kwargs):
            if kwargs.get("cu_seqlens") is not None or kwargs.get("seq_idx") is not None:
                raise ValueError(
                    f"Unsloth: `{func_name}` runs its PyTorch reference here (mamba_ssm's kernels cannot run "
                    f"on this GPU), which can't keep packed sequences apart. Turn off packing / padding-free."
                )
            return torch_function(*args, **kwargs)
        return reference

    if not _hub_func_factory_patched(_original, "_unsloth_mamba_ssm_torch"):
        def use_kernel_func_from_hub_with_fallback(func_name, package, internal_path = None):
            if package != "mamba_ssm":
                return _original(func_name, package, internal_path)
            def decorator(torch_function):
                torch_function = _refuse_packed_calls(torch_function, func_name)
                try:
                    return _hk.use_kernel_forward_from_hub(func_name)(torch_function)
                except Exception:
                    return torch_function
            return decorator
        use_kernel_func_from_hub_with_fallback._unsloth_mamba_ssm_torch = True
        use_kernel_func_from_hub_with_fallback.__wrapped__ = _original
        _hk.use_kernel_func_from_hub_with_fallback = use_kernel_func_from_hub_with_fallback
        try:
            setattr(_integrations, "use_kernel_func_from_hub_with_fallback", use_kernel_func_from_hub_with_fallback)
        except Exception:
            pass
    pass

    # Modules imported before this ran already hold the kernel: rebind to the reference it wraps.
    for _module_name, _module in list(sys.modules.items()):
        if _module is None:
            continue
        if not (_module_name.startswith("transformers.models.") or "unsloth_compiled_module" in _module_name):
            continue
        try:
            _items = list(_module.__dict__.items())
        except Exception:
            continue
        for _name, _fn in _items:
            if not callable(_fn) or isinstance(_fn, type):
                continue
            if isinstance(_fn, torch.nn.Module):
                # transformers 5.26+ (which requires `kernels`) binds a Func module whose forward closes over the wrapper.
                _cells = getattr(getattr(type(_fn), "forward", None), "__closure__", None) or ()
                _fn = next((c.cell_contents for c in _cells
                            if callable(c.cell_contents) and getattr(c.cell_contents, "__wrapped__", None) is not None), _fn)
            if getattr(_fn, "__wrapped__", None) is None:
                continue
            try:
                if not _resolves_to_mamba_ssm(_fn):
                    continue
                _reference = _fn
                while getattr(_reference, "__wrapped__", None) is not None:
                    _reference = _reference.__wrapped__
                if _reference is _fn or str(getattr(_reference, "__module__", "")).startswith("mamba_ssm"):
                    continue
                setattr(_module, _name, _refuse_packed_calls(_reference, _name))
            except Exception:
                pass
pass


def _force_slow_path_on_raising_mamba_mixers():
    """Make Jamba / Zamba take the slow path where they would raise instead.

    Both bind `use_fast_kernels = config.use_mamba_kernels` (True by default)
    and raise `Fast Mamba kernels are not available` when the kernels are
    missing (Jamba on transformers 4.x, Zamba up to 5.14), where every other
    Mamba family falls back to its PyTorch path. Idempotent.
    """
    import sys

    # 0b. Jamba and Zamba bind `self.use_fast_kernels = config.use_mamba_kernels`
    #     (True by default) at construction and RAISE inside that branch when the
    #     fast path is unavailable, so the pre-Ampere steps 0 and 1, or a missing
    #     mamba_ssm / causal_conv1d, turn their forward into `ValueError: Fast Mamba kernels are not available` instead
    #     of the slow path this guard promises. Wrapping the mixer is the only
    #     thing that clears the instance flag, so it must not hang off the
    #     module's `is_fast_path_available`:
    #       - transformers >= 5.3 assigns that name from inside the mixer's
    #         __init__ (`global is_fast_path_available`,
    #         models/zamba/modeling_zamba.py:257 on 5.5.0), so it is absent from
    #         the module dict until a mixer already exists, and 5.5's forward
    #         recomputes it as a local (line 449) anyway.
    #       - on 4.x it IS a module global, but step 1 has already made it False
    #         by the time the modeling module gets imported, so a truthiness gate
    #         never fired there either.
    #     Before the local-wheel check: step 0 alone is enough to make the fast
    #     path unavailable, and therefore enough to trigger the raise.
    #     `sys.modules.get`, never a getattr scan: transformers 5 registers ~200
    #     alias modules whose catch-all __getattr__ imports the real object.
    #     Local, not a module global: the test extracts this function by AST and
    #     execs it in a bare namespace.
    _raising_mixers = {
        "transformers.models.jamba.modeling_jamba" : "JambaMambaMixer",
        "transformers.models.zamba.modeling_zamba" : "ZambaMambaMixer",
    }
    for _name, _cls_name in _raising_mixers.items():
        _mod = sys.modules.get(_name, None)
        if _mod is None:
            continue
        try:
            _mixer = _mod.__dict__.get(_cls_name, None)
            if _mixer is None or _mixer.__dict__.get("_unsloth_slow_only", False):
                continue
            def _slow_only(self, *a, __orig = _mixer.forward, **kw):
                self.use_fast_kernels = False
                try:
                    # Jamba on transformers 5.5 reads `self.config.use_mamba_kernels`
                    # rather than the instance flag, and clears exactly this on its
                    # own fallback (models/jamba/modeling_jamba.py:470).
                    _config = getattr(self, "config", None)
                    if getattr(_config, "use_mamba_kernels", False):
                        _config.use_mamba_kernels = False
                except Exception:
                    pass
                return __orig(self, *a, **kw)
            _mixer.forward = _slow_only
            _mixer._unsloth_slow_only = True
        except Exception:
            pass
        pass
    pass

    # 0c. Step 0b can only reach a modeling module that is already imported, and
    #     on the `trust_remote_code = True` path there is never such a moment:
    #     unsloth returns from `unsloth_compile_transformers` before the
    #     pre_compile and post_compile phases (models/_utils.py:3277), so the
    #     only phase that ran is "init", at `import unsloth`, and
    #     `from_pretrained` imports modeling_zamba afterwards. Clear the flag on
    #     the CONFIG class instead, which needs no modeling import and is
    #     order-independent: both families bind `use_fast_kernels =
    #     config.use_mamba_kernels` in the mixer's __init__, so a config built
    #     after this point can no longer ask for kernels that are already gone.
    #     Importing the two configuration modules costs ~1ms and 2 modules
    #     inside a process that has already imported transformers, versus a
    #     `sys.meta_path` hook, which would have to stay installed for the whole
    #     process lifetime and tax every later import for one flag.
    #     The marker lives on the wrapper function, not on the class: the
    #     transformers 5 configs are strict dataclasses, and this leaves them
    #     with no attribute of ours. Locals only, since the test extracts this
    #     function by AST and execs it in a bare namespace.
    import importlib
    _raising_configs = {
        "transformers.models.jamba.configuration_jamba" : "JambaConfig",
        "transformers.models.zamba.configuration_zamba" : "ZambaConfig",
    }
    for _name, _cfg_name in _raising_configs.items():
        try:
            _cfg = importlib.import_module(_name).__dict__.get(_cfg_name, None)
            if _cfg is None or getattr(_cfg.__init__, "_unsloth_slow_only", False):
                continue
            def _slow_only_config(self, *a, __orig = _cfg.__init__, **kw):
                __orig(self, *a, **kw)
                try:
                    self.use_mamba_kernels = False
                except Exception:
                    pass
            _slow_only_config._unsloth_slow_only = True
            _cfg.__init__ = _slow_only_config
        except Exception:
            pass
        pass
pass


def patch_mamba_ssm_pre_ampere_fallback():
    """Force the Mamba slow path where mamba_ssm's Triton kernels cannot compile.

    Below sm_80 with Triton < 3.4 the kernels fail only once training starts
    (`PassManager::run failed`). `is_fast_path_available` is baked in at import,
    so flip the predicates (later imports) and the flag (already imported).
    A version check, not a trial compile at every import. Real NVIDIA CUDA only.
    """
    if not torch.cuda.is_available():
        return
    if getattr(torch.version, "hip", None) is not None:
        return  # ROCm: mamba_ssm's requirements are a different question
    try:
        major, minor = _weakest_cuda_capability()
    except Exception:
        return
    blocker = _mamba_ssm_fast_path_blocker((major, minor))
    if blocker is None:
        if (major, minor) < (8, 0):
            # Route mamba-ssm to the local package (patch_lazy_load_kernel_local_packages), which is trimmed.
            # falcon_mamba-ssm stays: Mamba-1 CUDA kernels, nothing autotuned, no local fallback.
            # An already-resolved Hub module may be bound into a modeling module: trim it too.
            _hub_packages = ()
            try:
                from transformers.integrations import hub_kernels as _hk
                _hk._HUB_KERNEL_MAPPING.pop("mamba-ssm", None)
                _resolved = _hk._KERNEL_MODULE_MAPPING.get("mamba-ssm", None)
                if isinstance(getattr(_resolved, "__name__", None), str):
                    _hub_packages = (_resolved.__name__,)
                if "mamba-ssm" in _hk._KERNEL_MODULE_MAPPING:
                    _hk._KERNEL_MODULE_MAPPING["mamba-ssm"] = None
            except Exception:
                pass
            # `import mamba_ssm` loads every ssd kernel module.
            try:
                import mamba_ssm  # noqa: F401
            except Exception:
                pass
            _single_mamba_ssm_autotune_config(_hub_packages)
        return  # Ampere or newer, or a Triton that compiles the kernels on sm_75

    import sys

    # 0. transformers 5 can also fetch these kernels from the Hub, through
    #    `lazy_load_kernel`, which needs no local wheel and never consults the
    #    predicates below. Drop the registry entries so it returns None and the
    #    fast path stays unavailable. Before the local-wheel check, since the
    #    Hub path is exactly the one that reaches a pre-Ampere GPU without one.
    try:
        from transformers.integrations import hub_kernels as _hk
        for _kernel in ("mamba-ssm", "falcon_mamba-ssm", "causal-conv1d"):
            _hk._HUB_KERNEL_MAPPING.pop(_kernel, None)
            # An already-resolved module has to go too. None is enough:
            # lazy_load_kernel only short-circuits on a real module object.
            _hk._KERNEL_MODULE_MAPPING[_kernel] = None
    except Exception:
        pass
    pass

    # 0b / 0c. Jamba and Zamba raise instead of taking the slow path.
    _force_slow_path_on_raising_mamba_mixers()

    # 0d. transformers 5.15+ binds mamba_ssm at modeling import, past steps 0 and 1.
    _bind_mamba_ssm_to_torch_reference()

    try:
        import mamba_ssm  # noqa: F401
    except Exception:
        return  # Not installed locally, and the Hub entries are already gone

    # 1. Modules imported LATER see the package as unavailable, so their
    #    `is_fast_path_available` evaluates to False at import time.
    try:
        import transformers.utils.import_utils as _iu
        for _pred in ("is_mamba_ssm_available", "is_mamba_2_ssm_available"):
            if hasattr(_iu, _pred):
                setattr(_iu, _pred, lambda: False)
    except Exception:
        pass
    pass

    # 2. Modules ALREADY imported have baked the flag in; flip it directly.
    #    Confined to transformers' own model modules so vLLM's independent
    #    Triton kernels are left alone. Jamba and Zamba are handled in 0b above,
    #    which does not depend on the flag being present or truthy.
    _touched = False
    for _name, _mod in list(sys.modules.items()):
        if not _name.startswith("transformers.models.") or _mod is None:
            continue
        # __dict__, not getattr: transformers 5 registers ~200 alias modules
        # named transformers.models.<m>.image_processing_<m>_fast whose
        # catch-all __getattr__ imports the real image processor, so a getattr
        # probe warns 200 times, drags in 3800 modules (3.8s measured) per
        # phase, and can propagate an ImportError out of `import unsloth`.
        if not _mod.__dict__.get("is_fast_path_available", False):
            continue
        # LFM2 / Qwen3-Next derive this flag from causal_conv1d / fla only.
        if not any(_mod.__dict__.get(_sym, None) is not None for _sym in (
            "selective_state_update", "mamba_chunk_scan_combined",
            "mamba_split_conv1d_scan_combined", "selective_scan_fn", "mamba_inner_fn",
        )):
            continue
        try:
            _mod.is_fast_path_available = False
            for _sym in (
                "selective_state_update",
                "mamba_chunk_scan_combined",
                "mamba_split_conv1d_scan_combined",
            ):
                if getattr(_mod, _sym, None) is not None:
                    setattr(_mod, _sym, None)
            _touched = True
        except Exception:
            pass
        pass
    pass

    print(
        f"Unsloth: Using the PyTorch slow path for Mamba models, since "
        f"mamba_ssm's Triton kernels cannot run here: {blocker}."
    )
    return _touched


TEMPORARY_PATCHES.append(patch_mamba_ssm_pre_ampere_fallback)


def _mamba_fast_kernels_missing():
    """True only when Jamba / Zamba cannot get the fast kernels from anywhere."""
    import importlib.util
    for _pkg in ("mamba_ssm", "causal_conv1d"):
        try:
            if importlib.util.find_spec(_pkg) is None:
                break
        except Exception:
            return False  # Unknown: keep upstream behaviour
    else:
        return False
    # transformers 5 can fetch the kernels from the Hub: mirror lazy_load_kernel's own gate.
    try:
        from transformers.integrations import hub_kernels as _hk
        if "mamba-ssm" not in getattr(_hk, "_HUB_KERNEL_MAPPING", {}):
            return True
        if "_kernels_available" in _hk.__dict__:
            return not _hk._kernels_available  # 5.2 - 5.10: `from kernels import ...` succeeded
        return not (_hk.is_kernels_available() and _hk.__dict__.get("_kernels_enabled", True))
    except Exception:
        return True
pass


def patch_mamba_kernels_missing_fallback():
    """Without mamba_ssm / causal_conv1d, Jamba and Zamba raise on any device.

    transformers 4.57 Jamba and Zamba up to 5.14 raise `Fast Mamba kernels are
    not available` in the first forward unless `use_mamba_kernels=False`;
    transformers 5.15 falls back to the slow path instead (#47527). Do the same.
    """
    if _mamba_fast_kernels_missing():
        _force_slow_path_on_raising_mamba_mixers()
pass
TEMPORARY_PATCHES.append(patch_mamba_kernels_missing_fallback)


def _mamba_fused_split_needs_causal_conv1d_unusable():
    """True when mamba_ssm is installed but causal_conv1d, which its fused split path calls unconditionally, is not usable."""
    try:
        import importlib.util
        if importlib.util.find_spec("mamba_ssm") is None:
            return False
    except Exception:
        return False
    try:
        import causal_conv1d
        from causal_conv1d.cpp_functions import causal_conv1d_fwd_function
    except Exception:
        return True
    if causal_conv1d_fwd_function is None:
        return True
    if getattr(causal_conv1d, "causal_conv1d_fn", None) is None:
        return True
    return False


def patch_mamba_fused_split_without_causal_conv1d():
    """transformers 5 binds mamba_ssm's fused split kernel whenever mamba_ssm imports; without causal_conv1d
    it raises `'NoneType' object is not callable` on the first training step. Resolve it to transformers'
    reference (None) so modeling code takes the split path (torch conv1d + mamba_ssm chunk scan)."""
    if not _mamba_fused_split_needs_causal_conv1d_unusable():
        return
    # Keep the fused path when its conv can run on Triton instead of causal_conv1d's C++ kernels.
    try:
        from .gdn_causal_conv1d import install_mamba_ssm_triton_conv
        if install_mamba_ssm_triton_conv():
            return
    except Exception:
        pass
    try:
        import transformers.integrations as _integrations
        from transformers.integrations import hub_kernels as _hk
    except Exception:
        return
    _original = getattr(_hk, "use_kernel_func_from_hub_with_fallback", None)
    if _original is None:
        return  # transformers < 5: gated by is_fast_path_available instead

    import sys

    if not _hub_func_factory_patched(_original, "_unsloth_no_causal_conv1d"):
        def use_kernel_func_from_hub_with_fallback(func_name, package, internal_path = None):
            if func_name != "mamba_split_conv1d_scan_combined" or package != "mamba_ssm":
                return _original(func_name, package, internal_path)
            def decorator(torch_function):
                try:
                    return _hk.use_kernel_forward_from_hub(func_name)(torch_function)
                except Exception:
                    return torch_function
            return decorator
        use_kernel_func_from_hub_with_fallback._unsloth_no_causal_conv1d = True
        use_kernel_func_from_hub_with_fallback.__wrapped__ = _original
        _hk.use_kernel_func_from_hub_with_fallback = use_kernel_func_from_hub_with_fallback
        try:
            setattr(_integrations, "use_kernel_func_from_hub_with_fallback", use_kernel_func_from_hub_with_fallback)
        except Exception:
            pass
    pass

    # Rebind already imported modules; `__dict__`, not getattr: transformers 5 alias modules import on access.
    for _module_name, _module in list(sys.modules.items()):
        if _module is None:
            continue
        if not (_module_name.startswith("transformers.models.") or "unsloth_compiled_module" in _module_name):
            continue
        try:
            _fn = _module.__dict__.get("mamba2_split_conv1d_scan_combined", None)
        except Exception:
            continue
        if _fn is None or getattr(_fn, "_unsloth_no_causal_conv1d", False):
            continue
        if not _resolves_to_mamba_ssm(_fn):
            continue
        _stub = functools.wraps(_fn)(lambda *a, **k: None)
        _stub._unsloth_no_causal_conv1d = True
        _module.mamba2_split_conv1d_scan_combined = _stub
    pass

    if not getattr(patch_mamba_fused_split_without_causal_conv1d, "_warned", False):
        patch_mamba_fused_split_without_causal_conv1d._warned = True
        logger.warning(
            "Unsloth: `causal_conv1d` is not usable, so Mamba2-family models "
            "(Falcon-H1, Nemotron-H, Granite-4 hybrid, Bamba, Zamba2) skip mamba_ssm's "
            "fused kernel and train with a PyTorch conv1d plus the chunked scan. "
            "Install a causal_conv1d build matching this torch for full speed."
        )
pass
TEMPORARY_PATCHES.append(patch_mamba_fused_split_without_causal_conv1d)


_LOCAL_KERNEL_PACKAGES = {
    "mamba-ssm"     : ("mamba_ssm", "ops.triton.ssd_combined"),
    "causal-conv1d" : ("causal_conv1d", None),
}


def _local_kernel_fallback_allowed():
    if os.environ.get("UNSLOTH_LOCAL_MAMBA_KERNELS", "1") == "0":
        return False
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        return False
    try:
        return _mamba_ssm_fast_path_blocker(_weakest_cuda_capability()) is None
    except Exception:
        return False
pass


def patch_lazy_load_kernel_local_packages():
    # transformers 5.15 dropped mamba-ssm / causal-conv1d from _HUB_KERNEL_MAPPING; lazy_load_kernel returns None for unmapped names without trying the local package.
    if not _local_kernel_fallback_allowed():
        return
    try:
        from transformers.integrations import hub_kernels
    except Exception:
        return
    original = getattr(hub_kernels, "lazy_load_kernel", None)
    if original is None or getattr(original, "_unsloth_local_packages", False):
        return
    hub_mapping = getattr(hub_kernels, "_HUB_KERNEL_MAPPING", None)
    if hub_mapping is None:
        return

    def _import_local(kernel_name):
        package, submodule = _LOCAL_KERNEL_PACKAGES[kernel_name]
        try:
            module = importlib.import_module(package)
            if submodule is not None:
                # Import ssd_combined so a broken install falls back to None, not a mid-forward crash.
                importlib.import_module(f"{package}.{submodule}")
            if package == "mamba_ssm":
                _retrim_mamba_ssm_autotune()
            return module
        except Exception as e:
            logger.info(f"Unsloth: local {package} unusable for kernel {kernel_name}: {e}")
            return None
    pass

    @functools.wraps(original)
    def lazy_load_kernel(kernel_name, *args, **kwargs):
        mapping = args[0] if args else kwargs.get("mapping", None)
        if mapping is None:
            mapping = getattr(hub_kernels, "_KERNEL_MODULE_MAPPING", {})
        if (
            kernel_name in _LOCAL_KERNEL_PACKAGES
            and kernel_name not in hub_mapping
            and not isinstance(mapping.get(kernel_name, None), type(os))
            and _local_kernel_fallback_allowed()
        ):
            module = _import_local(kernel_name)
            if module is not None:
                mapping[kernel_name] = module
                return module
        return original(kernel_name, *args, **kwargs)
    lazy_load_kernel._unsloth_local_packages = True
    lazy_load_kernel._unsloth_original = original
    hub_kernels.lazy_load_kernel = lazy_load_kernel
    # `from transformers.integrations import lazy_load_kernel` reads the package namespace.
    try:
        import transformers.integrations as integrations
        integrations.lazy_load_kernel = lazy_load_kernel
    except Exception:
        pass
pass
TEMPORARY_PATCHES.append(patch_lazy_load_kernel_local_packages)


def patch_datasets_map_worker_death_retry():
    """Retry `Dataset.map` single-process when a worker is killed outright.

    Long-text corpora can have the kernel OOM-kill a `dataset_num_proc`
    worker, which datasets turns into "One of the subprocesses has abruptly
    died during map operation", killing the run inside SFTTrainer.__init__.
    The map is issued deep inside TRL, so the user cannot disable
    multiprocessing themselves.

    Narrow by design: only a vanished worker (OOM-kill, segfault) matches, a
    genuine exception from the map function is re-raised as itself and still
    propagates, single-process maps re-raise untouched, and the retry cannot
    recurse because num_proc is pinned to 1.
    """
    try:
        from datasets import Dataset
    except Exception:
        return  # datasets not installed

    original_map = getattr(Dataset, "map", None)
    if original_map is None or getattr(original_map, "_unsloth_worker_death_retry", False):
        return

    import functools

    @functools.wraps(original_map)
    def map(self, *args, **kwargs):
        try:
            return original_map(self, *args, **kwargs)
        except RuntimeError as exc:
            if "abruptly died" not in str(exc):
                raise
            # num_proc has to end up as a keyword we can override, so a call
            # that passed it positionally is re-expanded into keywords first.
            call_args, call_kwargs = args, dict(kwargs)
            num_proc = call_kwargs.get("num_proc", None)
            if num_proc is None and args:
                try:
                    sig = inspect.signature(original_map)
                    if any(p.kind is p.VAR_POSITIONAL for p in sig.parameters.values()):
                        raise TypeError("cannot normalise *args")
                    bound = sig.bind(self, *args, **kwargs)
                    bound.apply_defaults()
                    num_proc = bound.arguments.get("num_proc", None)
                    var_kw = {}
                    for p in sig.parameters.values():
                        if p.kind is p.VAR_KEYWORD:
                            var_kw = bound.arguments.pop(p.name, None) or {}
                    bound.arguments.pop("self", None)
                    call_args = ()
                    call_kwargs = {**bound.arguments, **var_kw}
                except Exception:
                    call_args, call_kwargs = args, dict(kwargs)
                    num_proc = None
            if not isinstance(num_proc, int) or num_proc < 1:
                raise
            print(
                f"Unsloth: a dataset worker was killed with num_proc={num_proc} "
                f"(most likely out of system RAM). Retrying single-process; "
                f"this is slower but survives."
            )
            # None, not 1: datasets >= 4.1.0 gates the pool on
            # `num_proc is not None and num_proc >= 1` (arrow_dataset.py), so
            # num_proc=1 still forks a worker and the kernel can kill it again.
            call_kwargs["num_proc"] = None
            return original_map(self, *call_args, **call_kwargs)
    pass

    map._unsloth_worker_death_retry = True
    Dataset.map = map
    return True


TEMPORARY_PATCHES.append(patch_datasets_map_worker_death_retry)


def _gradient_checkpointing_donor(model):
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        GradientCheckpointingLayer = None
    from transformers import PreTrainedModel
    # Only the unset PreTrainedModel default: an explicit False (JetMoe, Blip-2) must keep raising.
    # transformers#49249 declares supports_activation_checkpointing and copies the old name onto every subclass.
    flag = "supports_activation_checkpointing"
    if flag not in vars(PreTrainedModel):
        flag = "supports_gradient_checkpointing"
    owner = next((k for k in type(model).__mro__ if flag in vars(k)), None)
    if owner is not PreTrainedModel:
        return None
    for name, module in model.named_modules():
        if not name or module is model:
            continue
        if GradientCheckpointingLayer is not None and isinstance(module, GradientCheckpointingLayer):
            return name
        if isinstance(module, PreTrainedModel) and getattr(type(module), "supports_gradient_checkpointing", False):
            return name
    return None
pass


def patch_gradient_checkpointing_enable_inherit():
    # Remote-code wrappers (Nemotron-3-Nano-Omni) leave supports_gradient_checkpointing False over
    # GradientCheckpointingLayer blocks; _set_gradient_checkpointing already walks submodules, only the gate is wrong.
    if os.environ.get("UNSLOTH_GC_INHERIT", "1") == "0":
        return
    try:
        from transformers import PreTrainedModel
    except Exception as e:
        return raise_error("transformers.PreTrainedModel", e)
    # transformers >= 5.23: the Trainer's activation_checkpointing_enable skips a class-level patch of the old name.
    name = next(
        (n for n in ("_activation_checkpointing_enable", "activation_checkpointing_enable") if hasattr(PreTrainedModel, n)),
        "gradient_checkpointing_enable",
    )
    original = getattr(PreTrainedModel, name)
    if getattr(original, "_unsloth_gc_inherit", False):
        return

    @functools.wraps(original)
    def gradient_checkpointing_enable(self, *args, **kwargs):
        if not getattr(self, "supports_gradient_checkpointing", False):
            donor = _gradient_checkpointing_donor(self)
            if donor is not None:
                # Instance only: the class and its other instances keep False.
                self.supports_gradient_checkpointing = True
                # transformers#49249's disable path reads only the new name.
                self.supports_activation_checkpointing = True
                logger.info(
                    f"Unsloth: {type(self).__name__} inherits gradient checkpointing support from {donor}."
                )
        return original(self, *args, **kwargs)
    gradient_checkpointing_enable._unsloth_gc_inherit = True
    gradient_checkpointing_enable._unsloth_original = original
    setattr(PreTrainedModel, name, gradient_checkpointing_enable)
pass
TEMPORARY_PATCHES.append(patch_gradient_checkpointing_enable_inherit)


def patch_GraniteMoeHybridMambaLayer_cuda_kernels_forward():
    try:
        import transformers.models.granitemoehybrid.modeling_granitemoehybrid
        from transformers.models.granitemoehybrid.modeling_granitemoehybrid import (
            GraniteMoeHybridMambaLayer,
            HybridMambaAttentionDynamicCache,
            apply_mask_to_padding_states,
            mamba_split_conv1d_scan_combined,
            mamba_chunk_scan_combined,
            selective_state_update,
            causal_conv1d_fn,
            causal_conv1d_update,
        )
    except:
        return

    def cuda_kernels_forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Optional[HybridMambaAttentionDynamicCache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        seq_idx: Optional[torch.IntTensor] = None,
    ):
        # 1. Gated MLP's linear projection
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        projected_states = self.in_proj(hidden_states)

        # Set up dimensions for reshapes later
        batch_size, seq_len, _ = hidden_states.shape
        groups_time_state_size = self.n_groups * self.ssm_state_size

        use_precomputed_states = (
            cache_params is not None
            and cache_params.has_previous_state
            and seq_len == 1
            and cache_params.conv_states[self.layer_idx].shape[0]
            == cache_params.ssm_states[self.layer_idx].shape[0]
            == batch_size
            and cache_position is not None
            and cache_position[0] > 0
        )

        # getting projected states from cache if it exists
        if use_precomputed_states:
            gate, hidden_states_B_C, dt = projected_states.squeeze(1).split(
                [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
            )

            # 2. Convolution sequence transformation
            hidden_states_B_C = causal_conv1d_update(
                hidden_states_B_C,
                cache_params.conv_states[self.layer_idx],
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                self.activation,
            )

            hidden_states, B, C = torch.split(
                hidden_states_B_C,
                [self.intermediate_size, groups_time_state_size, groups_time_state_size],
                dim=-1,
            )

            # 3. SSM transformation
            A = -torch.exp(self.A_log.float())  # (nheads,)
            A = A[:, None, ...][:, :, None].expand(-1, self.head_dim, self.ssm_state_size).to(dtype=torch.float32)
            dt = dt[:, :, None].expand(-1, -1, self.head_dim)
            dt_bias = self.dt_bias[:, None, ...].expand(-1, self.head_dim)
            D = self.D[:, None, ...].expand(-1, self.head_dim)
            B = B.view(batch_size, self.n_groups, B.shape[1] // self.n_groups)
            C = C.view(batch_size, self.n_groups, C.shape[1] // self.n_groups)
            hidden_states_reshaped = hidden_states.view(batch_size, self.num_heads, self.head_dim)
            hidden_states = selective_state_update(
                cache_params.ssm_states[self.layer_idx],
                hidden_states_reshaped,
                dt,
                A,
                B,
                C,
                D,
                z=None,
                dt_bias=dt_bias,
                dt_softplus=True,
            )
            hidden_states = hidden_states.view(batch_size, self.num_heads * self.head_dim)
            hidden_states = self.norm(hidden_states, gate)

            # 4. Final linear projection
            out = self.out_proj(hidden_states)[:, None, ...]
        # Fused calculations or step by step if no initialized cache is found
        else:
            A = -torch.exp(self.A_log.float())  # (num_heads) or (intermediate_size, state_size)
            dt_limit_kwargs = {} if self.time_step_limit == (0.0, float("inf")) else {"dt_limit": self.time_step_limit}

            # 2-4. Fused kernel for conv1d, SSM, and the final projection
            if self.training and cache_params is None:
                out = mamba_split_conv1d_scan_combined(
                    projected_states,
                    self.conv1d.weight.squeeze(1),
                    self.conv1d.bias,
                    self.dt_bias,
                    A,
                    D=self.D,
                    chunk_size=self.chunk_size,
                    seq_idx=seq_idx,
                    activation=self.activation,
                    rmsnorm_weight=self.norm.weight,
                    rmsnorm_eps=self.norm.variance_epsilon,
                    outproj_weight=self.out_proj.weight,
                    outproj_bias=self.out_proj.bias,
                    headdim=self.head_dim,
                    ngroups=self.n_groups,
                    norm_before_gate=False,
                    return_final_states=False,
                    **dt_limit_kwargs,
                )

            else:
                gate, hidden_states_B_C, dt = projected_states.split(
                    [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
                )

                # 2. Convolution sequence transformation
                # Init cache
                if cache_params is not None:
                    # storing the states
                    # If we just take xBC[:, :, -self.d_conv :], it will error if seqlen < self.d_conv
                    # Instead F.pad will pad with zeros if seqlen < self.d_conv, and truncate otherwise.
                    hidden_states_B_C_transposed = hidden_states_B_C.transpose(1, 2)
                    conv_states = nn.functional.pad(
                        hidden_states_B_C_transposed,
                        (self.conv_kernel_size - hidden_states_B_C_transposed.shape[-1], 0),
                    )
                    cache_params.conv_states[self.layer_idx].copy_(conv_states)

                if self.activation not in ["silu", "swish"]:
                    hidden_states_B_C = self.act(
                        self.conv1d(hidden_states_B_C.transpose(1, 2))[..., :seq_len].transpose(1, 2)
                    )
                else:
                    hidden_states_B_C = causal_conv1d_fn(
                        x=hidden_states_B_C.transpose(1, 2),
                        weight=self.conv1d.weight.squeeze(1),
                        bias=self.conv1d.bias,
                        activation=self.activation,
                        seq_idx=seq_idx,
                    ).transpose(1, 2)

                hidden_states_B_C = apply_mask_to_padding_states(hidden_states_B_C, attention_mask)
                hidden_states, B, C = torch.split(
                    hidden_states_B_C,
                    [self.intermediate_size, groups_time_state_size, groups_time_state_size],
                    dim=-1,
                )

                # 3. SSM transformation
                scan_output, ssm_state = mamba_chunk_scan_combined(
                    hidden_states.view(batch_size, seq_len, -1, self.head_dim),
                    dt,
                    A,
                    B.view(batch_size, seq_len, self.n_groups, -1),
                    C.view(batch_size, seq_len, self.n_groups, -1),
                    chunk_size=self.chunk_size,
                    D=self.D,
                    z=None,
                    seq_idx=seq_idx,
                    return_final_states=True,
                    dt_bias=self.dt_bias,
                    dt_softplus=True,
                    **dt_limit_kwargs,
                )

                # Init cache
                if ssm_state is not None and cache_params is not None:
                    cache_params.ssm_states[self.layer_idx].copy_(ssm_state)
                    cache_params.has_previous_state = True

                scan_output = scan_output.view(batch_size, seq_len, -1)
                # Multiply "gate" branch and apply extra normalization layer
                scan_output = self.norm(scan_output, gate)

                # 4. Final linear projection
                out = self.out_proj(scan_output)
        return out
    pass
    patch_function(transformers.models.granitemoehybrid.modeling_granitemoehybrid.GraniteMoeHybridMambaLayer, "cuda_kernels_forward", cuda_kernels_forward)
pass
TEMPORARY_PATCHES.append(patch_GraniteMoeHybridMambaLayer_cuda_kernels_forward)


def fix_mamba_ssm_float32():
    try:
        import mamba_ssm.ops.triton.ssd_chunk_scan
    except ImportError:
        return
    except Exception as e:
        return raise_error("mamba_ssm.ops.triton.ssd_chunk_scan", e)

    # Try getting file for mamba_ssm
    try:
        ssd_chunk_scan_file = inspect.getfile(mamba_ssm.ops.triton.ssd_chunk_scan)
        with open(ssd_chunk_scan_file, "r", encoding = "utf-8") as file: file = file.read()
    except Exception as e:
        return raise_error("mamba_ssm.ops.triton.ssd_chunk_scan", e)
    original_file = file

    # Find `dst = tl.dot(a, b)` / `dst += tl.dot(a, b)`
    plain_dot = r" ([a-zA-Z0-9\_]{1,}) (\=|\+\=) tl\.dot\(([a-zA-Z0-9\_]{1,})\, ([a-zA-Z0-9\_]{1,})\)"
    matches = list(re.finditer(plain_dot, file))
    for match in matches:
        old = match.group(0)
        dst, adder, a, b = match.groups()
        accumulator = '' if adder == "=" else f', acc = {dst}'
        # Change to float32 if float16 seen otherwise leave as original precision
        new = f" {dst} = tl.dot("\
            f"{a}.to(tl.float32), "\
            f"{b}.to(tl.float32)"\
            f"{accumulator})"
        file = file.replace(old, new)
    pass

    # File already upcast; a peer may have rewritten it after we imported, so reload unless loaded kernels are upcast.
    if file == original_file:
        module = mamba_ssm.ops.triton.ssd_chunk_scan
        sources = []
        for value in list(vars(module).values()):
            # Triton: Autotuner / Heuristics wrap the JITFunction in `.fn`, which holds its source in `.src`.
            for _ in range(4):
                src = getattr(value, "src", None)
                if isinstance(src, str):
                    if "tl.dot" in src: sources.append(src)
                    break
                value = getattr(value, "fn", None)
                if value is None: break
        if sources and not any(re.search(plain_dot, src) for src in sources):
            return
        try:
            importlib.reload(module)
        except Exception as e:
            return raise_error("mamba_ssm.ops.triton.ssd_chunk_scan", e)
        _retrim_mamba_ssm_autotune()
        return

    # Atomic rename, not open("w"): truncation lets a concurrent patcher read and write back an empty module.
    import tempfile
    tmp_file = None
    try:
        fd, tmp_file = tempfile.mkstemp(
            dir = os.path.dirname(ssd_chunk_scan_file), prefix = ".ssd_chunk_scan.", suffix = ".tmp",
        )
        with os.fdopen(fd, "w", encoding = "utf-8") as f: f.write(file)
        os.chmod(tmp_file, os.stat(ssd_chunk_scan_file).st_mode & 0o7777)
        os.replace(tmp_file, ssd_chunk_scan_file)
        tmp_file = None
        # Reload module since we editted it
        importlib.reload(mamba_ssm.ops.triton.ssd_chunk_scan)
        _retrim_mamba_ssm_autotune()
    except Exception as e:
        if tmp_file is not None:
            try: os.unlink(tmp_file)
            except OSError: pass
        return raise_error("mamba_ssm.ops.triton.ssd_chunk_scan", e)
pass
TEMPORARY_PATCHES.append(fix_mamba_ssm_float32)



def patch_MllamaVisionEncoderLayer():
    try:
        import math
        import inspect
        import transformers.models.mllama.modeling_mllama
        from transformers.models.mllama.modeling_mllama import (
            MllamaVisionConfig,
            MllamaVisionAttention,
            MllamaVisionMLP,
            MllamaVisionEncoder,
        )
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception as e:
        return raise_error("transformers.models.mllama.modeling_mllama", e)


    # ref: https://github.com/huggingface/transformers/blob/main/src/transformers/models/mllama/modeling_mllama.py#L275C1-L315C28
    class MllamaVisionEncoderLayer(GradientCheckpointingLayer):
        def __init__(self, config: MllamaVisionConfig, is_gated: bool = False):
            super().__init__()

            self.hidden_size = config.hidden_size
            self.num_attention_heads = config.attention_heads
            self.is_gated = is_gated
            self.intermediate_size = config.intermediate_size

            self.self_attn = MllamaVisionAttention(config)
            self.mlp = MllamaVisionMLP(config)

            self.input_layernorm = nn.LayerNorm(self.hidden_size, eps=config.norm_eps)
            self.post_attention_layernorm = nn.LayerNorm(self.hidden_size, eps=config.norm_eps)

            if is_gated:
                self.gate_attn = nn.Parameter(torch.ones(1) * math.pi / 4)
                self.gate_ffn = nn.Parameter(torch.ones(1) * math.pi / 4)

        def forward(
            self,
            hidden_state: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            hidden_states: Optional[torch.Tensor] = None,
        ):
            # transformers renamed the argument (MllamaVisionEncoder calls `hidden_states=` since 5.x, `hidden_state=` before).
            if hidden_state is None:
                hidden_state = hidden_states
            # Self Attention
            residual = hidden_state
            hidden_state = self.input_layernorm(hidden_state)
            hidden_state, attn_weights = self.self_attn(hidden_state, attention_mask=attention_mask)
            if self.is_gated:
                hidden_state = self.gate_attn.tanh() * hidden_state
            hidden_state = residual + hidden_state

            # Feed forward
            residual = hidden_state
            hidden_state = self.post_attention_layernorm(hidden_state)
            hidden_state = self.mlp(hidden_state)
            if self.is_gated:
                hidden_state = self.gate_ffn.tanh() * hidden_state
            hidden_state = residual + hidden_state

            return hidden_state

    try:
        vision_encoder_forward_source = inspect.getsource(MllamaVisionEncoder.forward)
        if "gradient_checkpointing" not in vision_encoder_forward_source:
            transformers.models.mllama.modeling_mllama.MllamaVisionEncoderLayer = MllamaVisionEncoderLayer
    except Exception as e:
        return raise_error("transformers.models.mllama.modeling_mllama.MllamaVisionEncoderLayer", e)

pass
TEMPORARY_PATCHES.append(patch_MllamaVisionEncoderLayer)


def patch_GradientCheckpointingLayer_keyword_inputs():
    # Reentrant checkpoint ignores kwargs: lift grad-requiring keyword tensors (Llama 4 / Mllama vision
    # layers get no grad; Mllama cross-attn walks the shared vision graph twice) to positional args.
    try:
        from functools import partial
        from transformers.modeling_layers import GradientCheckpointingLayer
        from transformers.modeling_layers import logger as modeling_layers_logger
        from unsloth_zoo.gradient_checkpointing import _KeywordArgumentCall
    except Exception as e:
        return raise_error("transformers.modeling_layers.GradientCheckpointingLayer", e)
    original = GradientCheckpointingLayer.__call__
    if getattr(original, "_unsloth_keyword_inputs", False): return
    # transformers 5.23+ checkpoints inside `forward` (wrapped per subclass in __init_subclass__), so a layer called
    # inside the checkpoint below would checkpoint itself a second time: turn its own off for that inner call.
    checkpoints_in_forward = "__init_subclass__" in GradientCheckpointingLayer.__dict__

    def _call_without_inner_checkpoint(self, *args, **kwargs):
        previous = self.gradient_checkpointing
        self.gradient_checkpointing = False
        try:
            return nn.Module.__call__(self, *args, **kwargs)
        finally:
            self.gradient_checkpointing = previous
    pass

    def __call__(self, *args, **kwargs):
        if not (self.gradient_checkpointing and self.training):
            return original(self, *args, **kwargs)
        keys = tuple(k for k, v in kwargs.items() if torch.is_tensor(v) and v.requires_grad)
        if not keys:
            return original(self, *args, **kwargs)
        message = f"Caching is incompatible with gradient checkpointing in {type(self).__name__}. Setting"
        changed = False
        if kwargs.get("use_cache"):
            kwargs["use_cache"] = False
            message += " `use_cache=False`,"
            changed = True
        if not getattr(self, "_can_checkpoint_with_cache", False):
            for name in ("past_key_values", "cache", "layer_past"):
                if kwargs.get(name) is not None:
                    kwargs[name] = None
                    message += f" `{name}=None`,"
                    changed = True
        if changed:
            modeling_layers_logger.warning_once(message.rstrip(",") + ".")
        constants = {k: v for k, v in kwargs.items() if k not in keys}
        inner = _call_without_inner_checkpoint if checkpoints_in_forward else nn.Module.__call__
        function = _KeywordArgumentCall(partial(inner, self), keys, constants)
        return self._gradient_checkpointing_func(function, *args, *(kwargs[k] for k in keys))
    pass
    __call__._unsloth_keyword_inputs = True
    __call__._unsloth_original = original
    GradientCheckpointingLayer.__call__ = __call__
pass
TEMPORARY_PATCHES.append(patch_GradientCheckpointingLayer_keyword_inputs)


# Patch Siglip for forced float32 / float16 only
def patch_SiglipEncoderLayer():
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "0": return
    try:
        import transformers.models.siglip.modeling_siglip
    except Exception as e:
        return raise_error("transformers.models.siglip.modeling_siglip", e)
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        output_attentions: Optional[bool] = False,
    ) -> tuple[torch.FloatTensor]:
        """SiglipEncoderLayer forward forced to float32 internals.

        hidden_states: (batch, seq_len, embed_dim); attention_mask:
        (batch, 1, q_len, kv_seq_len) with padding as large negatives.
        """
        hidden_states = hidden_states.to(torch.float32)
        residual = hidden_states

        hidden_states = self.layer_norm1(hidden_states)
        hidden_states, attn_weights = self.self_attn(
            hidden_states=hidden_states.to(torch.float16),
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        hidden_states = hidden_states.to(torch.float32)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states.to(torch.float16))
        hidden_states = hidden_states.to(torch.float32)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (attn_weights,)

        return outputs
    pass
    patch_function(transformers.models.siglip.modeling_siglip.SiglipEncoderLayer, "forward", forward)
pass
TEMPORARY_PATCHES.append(patch_SiglipEncoderLayer)


def patch_Lfm2VlMultiModalProjector():
    """Backport the transformers 5.0.0 fix for Lfm2VlMultiModalProjector.

    transformers 4.57.6 ignores config.projector_use_layernorm and always
    creates + applies nn.LayerNorm. LFM2.5-VL-1.6B has it False and ships no
    layer_norm weights, so the LayerNorm is randomly initialized and corrupts
    features.
    """
    try:
        import transformers.models.lfm2_vl.modeling_lfm2_vl as lfm2_vl_module
    except Exception:
        return

    Projector = getattr(lfm2_vl_module, "Lfm2VlMultiModalProjector", None)
    if Projector is None:
        return

    # Already patched or already has conditional logic (transformers >= 5.0.0)
    if hasattr(Projector, "_unsloth_patched") or "use_layer_norm" in (getattr(Projector.__init__, "__code__", None) and Projector.__init__.__code__.co_varnames or ()):
        return

    import torch.nn as nn
    original_init = Projector.__init__
    original_forward = Projector.forward

    def patched_init(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        self.use_layer_norm = getattr(config, "projector_use_layernorm", True)
        if not self.use_layer_norm:
            self.layer_norm = None

    def patched_forward(self, image_features):
        image_features = self.pixel_unshuffle(image_features)
        if getattr(self, "use_layer_norm", True) and self.layer_norm is not None:
            image_features = self.layer_norm(image_features)
        hidden_states = self.linear_1(image_features)
        hidden_states = self.act(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        return hidden_states

    Projector.__init__ = patched_init
    Projector.forward = patched_forward
    Projector._unsloth_patched = True
pass
TEMPORARY_PATCHES.append(patch_Lfm2VlMultiModalProjector)


def patch_peft_dispatch_bnb_4bit():
    """Fix PEFT dispatch_bnb_4bit reading compress_statistics on non-Params4bit weights.

    transformers 5.0+ changed BNB load order, so weights may still be
    nn.Parameter (not Params4bit) when PEFT reads .compress_statistics /
    .quant_type. Wrap dispatch to catch AttributeError and supply defaults.
    """
    try:
        import peft.tuners.lora.bnb as peft_bnb
        original_dispatch = peft_bnb.dispatch_bnb_4bit
    except (ImportError, AttributeError):
        return

    if hasattr(original_dispatch, "_unsloth_patched"):
        return

    def safe_dispatch_bnb_4bit(target, adapter_name, **kwargs):
        try:
            return original_dispatch(target, adapter_name, **kwargs)
        except AttributeError as e:
            if "compress_statistics" in str(e) or "quant_type" in str(e):
                # transformers 5.0+: weight not yet Params4bit; backfill attrs and retry.
                w = target.weight
                if not hasattr(w, "compress_statistics"):
                    w.compress_statistics = getattr(
                        target, "_bnb_compress_statistics", True
                    )
                if not hasattr(w, "quant_type"):
                    w.quant_type = getattr(target, "_bnb_quant_type", "nf4")
                return original_dispatch(target, adapter_name, **kwargs)
            raise

    safe_dispatch_bnb_4bit._unsloth_patched = True
    peft_bnb.dispatch_bnb_4bit = safe_dispatch_bnb_4bit
pass
TEMPORARY_PATCHES.append(patch_peft_dispatch_bnb_4bit)

def patch_trl_push_to_hub_token():
    """Make TrainingArguments.to_dict() always include push_to_hub_token.

    TRL 0.22.x-0.27.1 bare-pop "push_to_hub_token" in SFTTrainer /
    IterativeSFTTrainer __init__, but transformers 5.0+ drops it from
    to_dict(), so the pop raises KeyError. TRL 0.27.2+ pops it only below
    transformers 5 and SFTConfig rejects the key, so skip the patch there.
    """
    try:
        from unsloth_zoo.utils import Version
        import importlib.metadata
        import transformers
        if Version(transformers.__version__) < Version("5.0.0"):
            return  # Not needed pre-5.0, to_dict() already includes it
        if Version(importlib.metadata.version("trl")) >= Version("0.27.2"):
            return
        from transformers import TrainingArguments
        _original_to_dict = TrainingArguments.to_dict
        if getattr(_original_to_dict, "_unsloth_patched", False):
            return
        @functools.wraps(_original_to_dict)
        def _patched_to_dict(self):
            d = _original_to_dict(self)
            if "push_to_hub_token" not in d:
                d["push_to_hub_token"] = None
            return d
        _patched_to_dict._unsloth_patched = True
        TrainingArguments.to_dict = _patched_to_dict
    except Exception:
        pass
pass
TEMPORARY_PATCHES.append(patch_trl_push_to_hub_token)


def patch_trl_vision_model_mapping():
    """Fix DPO vision model detection for TRL 0.22.x + transformers 5.0+.

    transformers 5.0.0 renamed MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES to
    MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES, breaking TRL 0.22.x's bare
    import and preventing the DPO trainer from loading. Inject the old name as
    an alias before TRL imports it, and patch an already-loaded DPO module.
    """
    try:
        import transformers.models.auto.modeling_auto as auto_mod
    except ImportError:
        return
    # If the old name already exists and is populated, nothing to do
    existing = getattr(auto_mod, "MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES", None)
    if existing is not None and len(existing) > 0:
        return
    # Inject the old name as alias of the new name
    new_mapping = getattr(auto_mod, "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES", None)
    if new_mapping is not None:
        auto_mod.MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES = new_mapping
    # Also patch already-loaded DPO module if present
    try:
        import trl.trainer.dpo_trainer as dpo_mod
        dpo_current = getattr(dpo_mod, "MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES", None)
        if (dpo_current is None or len(dpo_current) == 0) and new_mapping is not None:
            dpo_mod.MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES = new_mapping
    except ImportError:
        pass
pass
TEMPORARY_PATCHES.append(patch_trl_vision_model_mapping)


def patch_vllm_safe_apply_chat_template():
    """Fix vLLM safe_apply_chat_template for transformers 5.0+.

    transformers 5.0.0 made apply_chat_template(tokenize=True) default
    return_dict=True (BatchEncoding instead of list[int]); vLLM doesn't pass
    return_dict=False, causing a TypeError in _validate_model_input. Wrap to
    inject return_dict=False when tokenize=True.
    """
    try:
        from unsloth_zoo.utils import Version
        import transformers
        if Version(transformers.__version__) < Version("5.0.0"):
            return

        import vllm.renderers.hf as hf_mod
        _original_safe_apply = getattr(hf_mod, "safe_apply_chat_template", None)
        if _original_safe_apply is None:
            return
        if getattr(_original_safe_apply, "_unsloth_patched", False):
            return

        def _patched_safe_apply(model_config, tokenizer, conversation, *,
                                tools=None, chat_template=None, tokenize=True, **kwargs):
            if tokenize:
                kwargs["return_dict"] = False
            return _original_safe_apply(
                model_config, tokenizer, conversation,
                tools=tools, chat_template=chat_template, tokenize=tokenize,
                **kwargs,
            )
        _patched_safe_apply._unsloth_patched = True
        hf_mod.safe_apply_chat_template = _patched_safe_apply
    except Exception:
        pass
pass
TEMPORARY_PATCHES.append(patch_vllm_safe_apply_chat_template)


def patch_apply_chat_template_return_dict():
    """Restore pre-5.0 return type for apply_chat_template(tokenize=True).

    transformers 5.0+ changed the default of return_dict from False to True.
    """
    try:
        from unsloth_zoo.utils import Version
        import transformers
        if Version(transformers.__version__) < Version("5.0.0"):
            return

        import inspect
        from transformers import PreTrainedTokenizerBase

        _original_apply = PreTrainedTokenizerBase.apply_chat_template
        if getattr(_original_apply, "_unsloth_patched", False):
            return

        try:
            _orig_sig = inspect.signature(_original_apply)
            _has_return_dict = "return_dict" in _orig_sig.parameters
        except Exception:
            _has_return_dict = True

        if not _has_return_dict:
            return

        def _patched_apply_chat_template(self, conversation, *args, **kwargs):
            tokenize = kwargs.get("tokenize", True)
            if tokenize and "return_dict" not in kwargs:
                kwargs["return_dict"] = False
            return _original_apply(self, conversation, *args, **kwargs)

        _patched_apply_chat_template._unsloth_patched = True
        PreTrainedTokenizerBase.apply_chat_template = _patched_apply_chat_template
    except Exception:
        pass
pass
TEMPORARY_PATCHES.append(patch_apply_chat_template_return_dict)


def patch_qwen2vl_image_processor_pixel_attrs():
    """Add max_pixels/min_pixels property shims to Qwen2VLImageProcessor.

    transformers 5.x moved these into self.size["longest_edge"/"shortest_edge"]
    but vLLM 0.15.x reads image_processor.max_pixels directly. Only patched on
    transformers >= 5.0.0 (4.x already sets them as instance attributes).
    """
    try:
        from unsloth_zoo.utils import Version
        import transformers
        if Version(transformers.__version__) < Version("5.0.0"):
            return  # 4.x already has max_pixels/min_pixels as instance attrs
    except Exception:
        return

    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    except ImportError:
        return

    # Only add shims if not already present as a class-level descriptor
    if not isinstance(Qwen2VLImageProcessor.__dict__.get("max_pixels"), property):
        @property
        def _max_pixels(self):
            return self.size.get("longest_edge", self.size.get("max_pixels", None))
        @property
        def _min_pixels(self):
            return self.size.get("shortest_edge", self.size.get("min_pixels", None))
        Qwen2VLImageProcessor.max_pixels = _max_pixels
        Qwen2VLImageProcessor.min_pixels = _min_pixels

    try:
        from transformers.models.qwen2_5_vl.image_processing_qwen2_5_vl import Qwen2_5_VLImageProcessor
        if not isinstance(Qwen2_5_VLImageProcessor.__dict__.get("max_pixels"), property):
            Qwen2_5_VLImageProcessor.max_pixels = _max_pixels
            Qwen2_5_VLImageProcessor.min_pixels = _min_pixels
    except (ImportError, NameError):
        pass
pass
TEMPORARY_PATCHES.append(patch_qwen2vl_image_processor_pixel_attrs)


def patch_idefics2_image_processor_leading_text_row():
    # Idefics2 image processors read processed_images[0][0] for channels/device, so a batch whose
    # first row is text-only raises IndexError. Put an image row first, then restore row order.
    import functools
    classes = []
    for module, names in (
        ("transformers.models.idefics2.image_processing_idefics2", ("Idefics2ImageProcessor",)),
        ("transformers.models.idefics2.image_processing_pil_idefics2", ("Idefics2ImageProcessorPil",)),
        ("transformers.models.idefics2.image_processing_idefics2_fast", ("Idefics2ImageProcessorFast",)),
    ):
        try:
            mod = importlib.import_module(module)
        except Exception:
            continue
        # __dict__ lookup: transformers 5.x serves old class names through a warning module __getattr__.
        classes.extend(mod.__dict__[n] for n in names if n in mod.__dict__)

    def _reorder(value, order, n):
        if hasattr(value, "shape") and len(value.shape) > 0 and value.shape[0] == n:
            return value[order]
        if isinstance(value, (list, tuple)) and len(value) == n:
            return type(value)(value[i] for i in order)
        return value

    for cls in classes:
        original = cls.__dict__.get("preprocess")
        if original is None or getattr(original, "_unsloth_leading_text_row", False):
            continue

        @functools.wraps(original)
        def preprocess(self, images, *args, _original = original, **kwargs):
            if (
                isinstance(images, (list, tuple)) and len(images) > 1
                and all(isinstance(row, (list, tuple)) for row in images)
                and len(images[0]) == 0 and any(len(row) > 0 for row in images)
            ):
                n = len(images)
                first = next(i for i, row in enumerate(images) if len(row) > 0)
                perm = [first] + [i for i in range(n) if i != first]
                inverse = [perm.index(i) for i in range(n)]
                out = _original(self, [images[i] for i in perm], *args, **kwargs)
                for key in list(out.keys()):
                    out[key] = _reorder(out[key], inverse, n)
                return out
            return _original(self, images, *args, **kwargs)
        preprocess._unsloth_leading_text_row = True
        cls.preprocess = preprocess
pass
TEMPORARY_PATCHES.append(patch_idefics2_image_processor_leading_text_row)


def patch_deepseek_v2_moe_alias():
    # transformers 5.x renamed DeepseekV2MoE -> DeepseekV2Moe; trust_remote_code
    # models (e.g. DeepSeek-OCR) still import the old name. Alias it back when
    # absent. Skip on 4.x (rename does not exist) to avoid eagerly importing the
    # deepseek_v2 module on every startup.
    try:
        import importlib, transformers
        from unsloth_zoo.utils import Version
        if Version(transformers.__version__) < Version("5.0.0"):
            return
        m = importlib.import_module(
            "transformers.models.deepseek_v2.modeling_deepseek_v2")
    except Exception:
        return
    if not hasattr(m, "DeepseekV2MoE") and hasattr(m, "DeepseekV2Moe"):
        m.DeepseekV2MoE = m.DeepseekV2Moe
pass
TEMPORARY_PATCHES.append(patch_deepseek_v2_moe_alias)


def patch_trl_entropy_from_logits():
    """trl logs a token-entropy metric from logits Unsloth does not materialise.

    `SFTTrainer.compute_loss` does, with no flag to turn it off other than
    `use_liger_kernel`:

        if not self.args.use_liger_kernel:
            with torch.no_grad():
                per_token_entropy = entropy_from_logits(outputs.logits)

    A [batch, seq, vocab] float32 tensor is the largest allocation in an SFT
    step and Unsloth never materialises it, so a diagnostic metric became a
    hard training failure, in two shapes, both seen live:

      Qwen3_(32B)_A100   NotImplementedError: Unsloth: Logits are empty from
                         2024.11 onwards ... set UNSLOTH_RETURN_LOGITS=1
      Spark_TTS_(0_5B)   TypeError: iteration over a 0-d tensor
                         (trl/trainer/utils.py, per_token_entropies.extend)

    The advice in the first cannot be taken: UNSLOTH_RETURN_LOGITS=1 buys the
    metric back by giving up the memory saving the user came for. So the metric
    degrades instead, reporting 0.0 and saying once why, since silently logging
    a zero would look like a real measurement.

    Patched on `trl.trainer.sft_trainer` as well as `trl.trainer.utils`, which
    binds the name at import, so patching only the source module would be a
    no-op for the one caller that matters.
    """
    try:
        import torch
        import trl.trainer.utils as _utils
    except Exception:
        return

    original = getattr(_utils, "entropy_from_logits", None)
    if original is None or getattr(original, "_unsloth_patched", False):
        return

    _warned = [False]

    def _unusable(logits):
        """Checked on the object, not the exception text. `EmptyLogits.__getattr__`
        hands back the `raise_logits_error` function for every attribute, so what
        blows up depends on which attribute this trl touches first: `.split(...)`
        raises NotImplementedError, `logits.shape[:-1]` subscripts a function and
        raises TypeError. Keying on either message fixes one trl and misses the
        other. Matched by name because unsloth_zoo must not import unsloth.
        """
        if logits is None:
            return True
        if type(logits).__name__ == "EmptyLogits":
            return True
        if isinstance(logits, torch.Tensor) and (logits.numel() == 0 or logits.dim() < 2):
            return True
        return False

    def _warn_once():
        if _warned[0]:
            return
        _warned[0] = True
        logger.warning(
            "Unsloth: your trl version logs a token-entropy metric computed "
            "from the full logits, which Unsloth does not materialise (that is "
            "where the memory saving comes from). Entropy will be reported as "
            "0.0. Set UNSLOTH_RETURN_LOGITS=1 before training if you need the "
            "real value and can afford the memory."
        )

    def _metric_device(logits):
        """Device trl will gather this scalar on.

        trl hands the result straight to `accelerator.gather_for_metrics`, whose
        distributed path allocates on `PartialState().device` and calls NCCL,
        which rejects a CPU tensor ("Tensors must be CUDA and dense"). The
        masked branch is rescued by multiplying with a device-resident
        attention_mask, but the padding-free branch is a bare mean(), so a
        multi-GPU run would swap one crash for another. Asked of accelerate
        rather than guessed, and only once it is already initialised, so a
        single-process run keeps the CPU scalar accelerate leaves alone.

        A tensor's own device is only trusted when it is NOT cpu. The
        fused-loss path returns a module-level `EMPTY_LOGITS = torch.empty(0)`
        (fused_losses/forward_adapter.py), built at import time and therefore
        always on cpu no matter which device the run is on, so following it
        would hand NCCL a CPU scalar on exactly the distributed run this
        function exists for.
        """
        if isinstance(logits, torch.Tensor) and logits.device.type != "cpu":
            return logits.device
        try:
            from accelerate.state import PartialState
            if PartialState._shared_state:
                return PartialState().device
        except Exception:
            pass
        return logits.device if isinstance(logits, torch.Tensor) else None

    # 0-d so it broadcasts against attention_mask in both of the caller's
    # branches: sum(0 * mask)/sum(mask) and mean(0) are both 0.0, neither raises.
    def _no_entropy(logits = None):
        return torch.zeros((), dtype = torch.float32, device = _metric_device(logits))

    @functools.wraps(original)
    def entropy_from_logits(logits, *args, **kwargs):
        if _unusable(logits):
            _warn_once()
            return _no_entropy(logits)
        try:
            return original(logits, *args, **kwargs)
        except TypeError as e:
            # Backstop for a shape the check above did not anticipate. Narrow:
            # anything else from inside entropy_from_logits is a real bug and
            # must still raise, or this hides it on every single step.
            if "iteration over a 0-d tensor" not in str(e):
                raise
            _warn_once()
            return _no_entropy(logits)

    entropy_from_logits._unsloth_patched = True
    # Exposed so the SFT wrapper can mute this for its probing call. That call
    # may be about to fail on the SECOND logits read, in which case the
    # wrapper reports that both metrics are omitted and this message, which
    # promises entropy as 0.0, would contradict it on the very first step.
    entropy_from_logits._unsloth_warned = _warned
    for _mod_name in ("trl.trainer.utils", "trl.trainer.sft_trainer"):
        try:
            _mod = importlib.import_module(_mod_name)
        except Exception:
            continue
        if getattr(_mod, "entropy_from_logits", None) is original:
            _mod.entropy_from_logits = entropy_from_logits
pass
TEMPORARY_PATCHES.append(patch_trl_entropy_from_logits)


# trl >= 1.0 injects these into the forward kwargs when `use_liger_kernel` is
# on, because its liger path expects a liger-patched forward to consume them
# (trl 1.9.2 sft_trainer.py:1718-1735). An Unsloth model is not liger-patched,
# so they must not ride along when the flag is forced on below.
_SFT_LIGER_ONLY_FORWARD_KWARGS = frozenset((
    "skip_logits",
    "return_token_accuracy",
    "use_token_scaling",
))
_SFT_SHIELDED_INPUT_TYPES = {}


def _sft_shielded_inputs(inputs, contents):
    """Liger-only kwargs dropped in the same mapping type, as compute_loss injects only there."""
    if not isinstance(inputs, Mapping):
        return contents
    cls = type(inputs)
    shielded = _SFT_SHIELDED_INPUT_TYPES.get(cls, None)
    if shielded is None:
        def __setitem__(self, key, value, _cls = cls):
            if key in _SFT_LIGER_ONLY_FORWARD_KWARGS: return
            _cls.__setitem__(self, key, value)
        try:
            shielded = type("Unsloth" + cls.__name__, (cls,), {"__setitem__" : __setitem__})
        except Exception:
            return contents
        _SFT_SHIELDED_INPUT_TYPES[cls] = shielded
    try:
        return shielded(contents)
    except Exception:
        return contents
pass


def _sft_logits_are_unusable(logits):
    """Same predicate `patch_trl_entropy_from_logits` applies to its argument.

    Kept separate rather than shared because that one is closed over the
    entropy patch and matched by name: unsloth_zoo must not import unsloth, so
    the sentinel is recognised by class name, and the fused-loss path returns a
    real 0-element tensor (`fused_losses/forward_adapter.py: EMPTY_LOGITS =
    torch.empty(0)`) instead.
    """
    if logits is None: return True
    if type(logits).__name__ == "EmptyLogits": return True
    if isinstance(logits, torch.Tensor) and (logits.numel() == 0 or logits.dim() < 2):
        return True
    return False
pass


_SFT_NO_LOGITS = object()


def _sft_empty_logits_outputs(exception):
    """The `outputs` object trl was holding, if its logits were the sentinel.

    Returned rather than just a bool so the caller can replay `aux_loss` off
    it: that metric is not logits-derived, but it lives inside the same
    `if not self.args.use_liger_kernel` block, so skipping the block to avoid
    the logits would silently drop it for MoE runs.
    """
    tb = getattr(exception, "__traceback__", None)
    while tb is not None:
        frame = tb.tb_frame
        if "outputs" in frame.f_locals:
            outputs = frame.f_locals["outputs"]
            try:
                # A default of None would be indistinguishable from a model
                # that really does set `logits = None`, and _..._are_unusable
                # calls that unusable. An output object with no `logits` at all
                # is somebody's broken contract, not our sentinel, and must
                # keep raising.
                logits = getattr(outputs, "logits", _SFT_NO_LOGITS)
                unusable = (logits is not _SFT_NO_LOGITS
                            and _sft_logits_are_unusable(logits))
            except Exception:
                unusable = False
            if unusable: return outputs
        tb = tb.tb_next
    return None
pass


def _sft_inputs_slot(args, kwargs):
    """Where `inputs` sits in a `compute_loss(self, model, inputs, ...)` call."""
    if len(args) > 1: return 1, args[1]
    if "inputs" in kwargs: return "inputs", kwargs["inputs"]
    return None, None
pass


def _sft_mute_entropy_warning():
    """Silence the entropy patch for one probing call; returns a restore token."""
    try:
        import trl.trainer.utils as _u
        flag = getattr(getattr(_u, "entropy_from_logits", None), "_unsloth_warned", None)
        if flag is None: return None
        was, flag[0] = flag[0], True
        return (flag, was)
    except Exception:
        return None
pass


def _sft_aux_loss_count(self):
    """How many aux_loss values trl has logged for the current mode.

    `.get`, never `[...]`: `_metrics[mode]` is a `defaultdict(list)`, so a
    subscript CREATES the key, and this runs on every step including dense
    ones that will never have an aux_loss. trl's `SFTTrainer.log` averages
    every key it finds with `sum(val) / len(val)` (sft_trainer.py:1194), so
    one empty list left behind is a ZeroDivisionError at the first log.
    """
    metrics = getattr(self, "_metrics", None)
    if not isinstance(metrics, dict): return None
    mode = "train" if getattr(getattr(self, "model", None), "training", True) else "eval"
    bucket = metrics.get(mode)
    if bucket is None: return None
    try:
        return len(bucket.get("aux_loss") or ())
    except Exception:
        return None
pass


def _sft_replay_aux_loss(self, outputs, before):
    """Log the aux_loss the skipped block would have logged.

    aux_loss is not logits-derived, but on trl 0.23.0 through 0.25.x it sits
    INSIDE the same `if not self.args.use_liger_kernel` block as the accuracy
    metric, so turning that flag on to dodge the logits drops it too, silently,
    for exactly the MoE runs (`output_router_logits = True`) that want it.

    Gated on the count rather than on a version, because trl 1.x moved this out
    to `# applies to both Liger and non-Liger` (1.9.2 sft_trainer.py:1826) and
    logs it regardless, where appending again would double-count. 0.22.2 has no
    aux_loss in this trainer at all.
    """
    if outputs is None or before is None: return
    if not getattr(self, "aux_loss_enabled", False): return
    if (_sft_aux_loss_count(self) or 0) > before: return
    aux = getattr(outputs, "aux_loss", None)
    if aux is None: return
    try:
        metrics = self._metrics["train" if self.model.training else "eval"]
        metrics["aux_loss"].append(
            self.accelerator.gather_for_metrics(aux).mean().item()
        )
    except Exception:
        # A lost diagnostic must never take down the step that produced it.
        pass
pass


def _sft_call_without_logits_metrics(original, self, args, kwargs, contents = None):
    """Run trl's own `compute_loss` with its logits-derived metrics turned off.

    Every version in the supported range gates that section on
    `self.args.use_liger_kernel` ("liger doesn't return logits"), which is
    exactly the "there are no logits" condition, so the flag is trl's own off
    switch for it. Only forced when the user had it off; a real liger run is
    left alone. `contents` replays the mapping as it was BEFORE a failed first
    attempt, which may have popped `labels` out of it (transformers
    `Trainer.compute_loss` does exactly that when `compute_loss_func` or label
    smoothing is set).
    """
    targs = getattr(self, "args", None)
    previous = getattr(targs, "use_liger_kernel", None)
    if previous is None or previous:
        return original(self, *args, **kwargs), None
    # Ask for the outputs only when there is an aux_loss to rescue off them, so
    # the ordinary path keeps trl's exact call shape.
    asked = args[2] if len(args) > 2 else kwargs.get("return_outputs", False)
    force = bool(getattr(self, "aux_loss_enabled", False)) and not asked
    if force:
        # Replace the positional slot rather than adding a keyword beside it:
        # `compute_loss(model, inputs, False, ...)` is a legal public call, and
        # doing both would raise "got multiple values for argument".
        if len(args) > 2:
            args = args[:2] + (True,) + args[3:]
        else:
            kwargs = dict(kwargs)
            kwargs["return_outputs"] = True
    slot, inputs = _sft_inputs_slot(args, kwargs)
    if slot is not None:
        shielded = _sft_shielded_inputs(inputs, inputs if contents is None else contents)
        if slot == "inputs":
            kwargs = dict(kwargs)
            kwargs["inputs"] = shielded
        else:
            args = args[:slot] + (shielded,) + args[slot + 1:]
    targs.use_liger_kernel = True
    try:
        with warnings.catch_warnings():
            # trl >= 1.0 tells the user to file a liger-kernel bug when the
            # flag is on and the outputs carry no token_accuracy
            # (sft_trainer.py:1821). There is no liger here, so that report
            # would be sent to the wrong project.
            warnings.filterwarnings("ignore", message = ".*token_accuracy.*")
            result = original(self, *args, **kwargs)
    finally:
        targs.use_liger_kernel = previous
    # Take the outputs whenever they are there, not only when we asked. An
    # eval or predict step arrives with return_outputs already True
    # (Trainer.prediction_step), so `force` is False and the side channel would
    # otherwise be empty for exactly the batches that still want aux_loss.
    _outputs = result[1] if isinstance(result, tuple) and len(result) == 2 else None
    if force and _outputs is not None:
        # We asked for these, the caller did not: hand back only the loss.
        result = result[0]
    return result, _outputs
pass


def _sft_wrap_compute_loss(original):
    """The wrapper installed below; separated so it can be driven against a
    stand-in for a trl version that is not the one installed."""

    @functools.wraps(original)
    def compute_loss(self, *args, **kwargs):
        # Per trainer, not per process: two SFTTrainers can live in one process
        # and only one of them may be running an Unsloth model.
        if getattr(self, "_unsloth_logits_are_empty", False):
            before = _sft_aux_loss_count(self)
            result, outputs = _sft_call_without_logits_metrics(
                original, self, args, kwargs)
            _sft_replay_aux_loss(self, outputs, before)
            return result
        # A failed attempt leaves state behind: it advanced the token counter,
        # appended the metrics it got as far as, and let transformers pop
        # `labels` out of the inputs. All three are replayed to the retry as
        # they were, so nothing is counted twice and nothing is missing.
        counter = getattr(self, "_total_train_tokens", None)
        metrics = getattr(self, "_metrics", None)
        lengths = {k : {n : len(v) for n, v in d.items()} for k, d in metrics.items()} \
            if isinstance(metrics, dict) else None
        _, inputs = _sft_inputs_slot(args, kwargs)
        contents = dict(inputs) if isinstance(inputs, Mapping) else None
        aux_before = _sft_aux_loss_count(self)
        # This first call is a probe. If it fails on the second logits read the
        # warning below replaces the entropy patch's, which promises a 0.0 that
        # is not going to be reported after all.
        muted = _sft_mute_entropy_warning()
        try:
            result = original(self, *args, **kwargs)
        except Exception as e:
            outputs = _sft_empty_logits_outputs(e)
            if outputs is None:
                if muted is not None: muted[0][0] = muted[1]
                raise
            if counter is not None:
                self._total_train_tokens = counter
            if lengths is not None:
                for k, d in metrics.items():
                    seen = lengths.get(k, {})
                    for n, v in list(d.items()):
                        # Delete a key the probe invented rather than emptying
                        # it. trl's log averages every key with
                        # sum(val) / len(val), so an emptied list left in place
                        # is a ZeroDivisionError at the first logging step.
                        if n in seen: del v[seen[n]:]
                        else: del d[n]
            logger.warning(
                "Unsloth: your trl version logs entropy and mean_token_accuracy "
                "from the full logits, which Unsloth does not materialise (that "
                "is where the memory saving comes from). Both will be omitted. "
                "Set UNSLOTH_RETURN_LOGITS=1 before training if you need them "
                "and can afford the memory."
            )
            retried, retry_outputs = _sft_call_without_logits_metrics(
                original, self, args, kwargs, contents)
            # Latched only now. If the retry raises too, the logits were wanted
            # by something other than the metric block (trl's loss_type='dft',
            # a custom loss), and latching would keep this trainer in the
            # no-logits path for the rest of the process -- including a rerun
            # with UNSLOTH_RETURN_LOGITS=1, which would then never re-probe.
            self._unsloth_logits_are_empty = True
            _sft_replay_aux_loss(
                self, outputs if retry_outputs is None else retry_outputs, aux_before)
            return retried
        else:
            # No failure, so the entropy message (if it wanted to fire) was
            # accurate after all: let the next step emit it.
            if muted is not None: muted[0][0] = muted[1]
            return result
    compute_loss._unsloth_patched = True
    return compute_loss
pass


def patch_trl_sft_logits_metrics():
    """The entropy rebind above is not enough: trl's SFTTrainer.compute_loss
    touches `outputs.logits` a second time, inline, for mean_token_accuracy.

        trl 0.22.2  sft_trainer.py:1080  shift_logits = outputs.logits[..., :-1, :]
        trl 0.24.0  sft_trainer.py:1146  shift_logits = outputs.logits[..., :-1, :]
        trl 0.25.1  sft_trainer.py:1151  shift_logits = outputs.logits[..., :-1, :]
        trl 1.9.2   sft_trainer.py:1769  shift_logits = outputs.logits[..., :-1, :]

    On trl 1.x that line runs BEFORE entropy_from_logits, so rebinding the
    helper cannot help there at all. There is no helper to rebind for the
    accuracy block, so the whole logits-derived metric section is skipped
    instead -- and only after a run has actually proved its logits are empty,
    so a non-Unsloth trl user keeps the real metrics and pays nothing but one
    `try`.
    """
    try:
        import trl.trainer.sft_trainer as _sft
    except Exception:
        return
    trainer = getattr(_sft, "SFTTrainer", None)
    original = getattr(trainer, "compute_loss", None)
    if original is None or getattr(original, "_unsloth_patched", False):
        return
    trainer.compute_loss = _sft_wrap_compute_loss(original)
pass
TEMPORARY_PATCHES.append(patch_trl_sft_logits_metrics)

def patch_longrope_impossible_attention_factor():
    """Ignore a LongRoPE `attention_factor` that cannot be a real one.

    The factor is by construction

        sqrt(1 + log(factor) / log(original_max_position_embeddings))

    a number near 1. transformers derives that when the key is absent, but
    takes the config's word for it when present, and
    unsloth/Phi-3.5-mini-instruct{,-bnb-4bit} set it equal to `factor` (32.0),
    roughly 27x the real value. Nothing raises; the model just predicts badly
    (4.74 vs 2.13 cross-entropy on the same text).

    The signature is exact on purpose: attention_factor == factor AND
    factor > 2. A genuine attention factor is never the extension ratio and
    never much above 1.5. The real remedy is republishing those configs.
    """
    try:
        import functools
        import math
        from transformers import modeling_rope_utils as _rope
    except Exception:
        return
    original = getattr(_rope, "_compute_longrope_parameters", None)
    if original is None or getattr(original, "_unsloth_patched", False):
        return

    def _sanitise(config):
        scaling = getattr(config, "rope_scaling", None)
        if not isinstance(scaling, dict):
            return
        factor = scaling.get("factor")
        attention_factor = scaling.get("attention_factor")
        if attention_factor is None or factor is None:
            return
        try:
            if float(attention_factor) != float(factor) or float(factor) <= 2.0:
                return
        except (TypeError, ValueError):
            return
        original_max = getattr(config, "original_max_position_embeddings", None) \
            or getattr(config, "max_position_embeddings", None)
        try:
            correct = math.sqrt(1 + math.log(float(factor)) / math.log(float(original_max)))
        except (TypeError, ValueError, ZeroDivisionError):
            correct = None
        cleaned = dict(scaling)
        cleaned.pop("attention_factor", None)
        try:
            config.rope_scaling = cleaned
        except Exception:
            return
        print(
            f"Unsloth: This model's config sets a LongRoPE attention_factor of "
            f"{attention_factor}, which equals its extension factor and cannot be "
            f"a real attention factor"
            + (f" (the derived value is {correct:.4f})" if correct else "")
            + ". Ignoring it so attention is scaled correctly."
        )

    # Everything but `config` is forwarded untouched: on transformers 5 every
    # other parameter has a default and `_init_weights` calls the rope init as
    # `rope_fn(module.config)`, so naming `device` here would make every
    # LongRoPE model fail to load with a missing-argument TypeError.
    @functools.wraps(original)
    def _compute_longrope_parameters(config, *args, **kwargs):
        try:
            _sanitise(config)
        except Exception:
            # Never let the guard itself break a model that would have loaded.
            pass
        return original(config, *args, **kwargs)

    _compute_longrope_parameters._unsloth_patched = True
    try:
        _rope._compute_longrope_parameters = _compute_longrope_parameters
        # Models resolve the callable through this dict, not the module
        # attribute, so patching only the attribute would be a no-op.
        if getattr(_rope, "ROPE_INIT_FUNCTIONS", None) is not None:
            if _rope.ROPE_INIT_FUNCTIONS.get("longrope") is original:
                _rope.ROPE_INIT_FUNCTIONS["longrope"] = _compute_longrope_parameters
    except Exception:
        return
pass
TEMPORARY_PATCHES.append(patch_longrope_impossible_attention_factor)


def patch_relu_squared_activation_dtype():
    """`torch.square` autocasts to float32, breaking Nemotron-H's bf16 `index_add_`; use y * y."""
    try:
        import transformers.activations as activations_module
    except Exception:
        return
    activation_class = getattr(activations_module, "ReLUSquaredActivation", None)
    if activation_class is None or getattr(activation_class, "_unsloth_dtype_patched", False):
        return

    def forward(self, input):
        relu_applied = torch.nn.functional.relu(input)
        return relu_applied * relu_applied

    activation_class.forward = forward
    activation_class._unsloth_dtype_patched = True
pass
TEMPORARY_PATCHES.append(patch_relu_squared_activation_dtype)


def _lora_integer_input(self, x):
    """Prefer the autocast dtype: casting to compute_dtype (float32 default) promotes the output."""
    if x.is_floating_point() or x.is_complex():
        return x
    dtype = None
    try:
        if torch.is_autocast_enabled(x.device.type):
            dtype = torch.get_autocast_dtype(x.device.type)
    except Exception:
        dtype = None
    if dtype is None:
        dtype = getattr(self.base_layer, "compute_dtype", None)
    if dtype is None:
        for adapter in self.active_adapters:
            if adapter in self.lora_A:
                dtype = self.lora_A[adapter].weight.dtype
                break
    return x.to(dtype) if dtype is not None else x
pass


def patch_peft_lora_integer_input():
    """Nemotron-H feeds uint8 zeros to idle 4-bit experts; PEFT LoRA under autocast then fails."""
    try:
        import peft.tuners.lora.bnb as peft_bnb
        Linear4bit = getattr(peft_bnb, "Linear4bit", None)
    except Exception:
        return
    if Linear4bit is None:
        return
    original_forward = Linear4bit.__dict__.get("forward")
    if original_forward is None or getattr(original_forward, "_unsloth_integer_input", False):
        return

    @functools.wraps(original_forward)
    def forward(self, x, *args, **kwargs):
        if isinstance(x, torch.Tensor) and not x.is_floating_point():
            x = _lora_integer_input(self, x)
        return original_forward(self, x, *args, **kwargs)

    forward._unsloth_integer_input = True
    Linear4bit.forward = forward
pass
TEMPORARY_PATCHES.append(patch_peft_lora_integer_input)


def _list_main_input_numel(value):
    if all(isinstance(v, torch.Tensor) for v in value):
        return sum(v.numel() for v in value)
    return None


def _trainer_flops_delegate():
    # 4.x Trainer delegates to ModuleUtilsMixin.floating_point_ops; 5.0+ has neither (checked 5.0.0-5.25.0).
    try:
        from transformers.modeling_utils import ModuleUtilsMixin
    except Exception:
        return True
    return callable(getattr(ModuleUtilsMixin, "floating_point_ops", None))


def _stock_flops_owner(trainer, model, delegates):
    # Whose num_parameters the stock 6 * tokens * num_parameters uses; None if 4.x's model.floating_point_ops is overridden.
    if not delegates:
        return model if hasattr(model, "num_parameters") else None
    try:
        from transformers.modeling_utils import ModuleUtilsMixin
    except Exception:
        return None
    flops = getattr(model, "floating_point_ops", None)
    owner = getattr(flops, "__self__", None)
    stock = getattr(ModuleUtilsMixin, "floating_point_ops", None)
    if stock is None or getattr(flops, "__func__", None) is not stock or owner is None:
        return None
    tokens = getattr(owner, "estimate_tokens", None)
    if getattr(tokens, "__func__", None) is not getattr(ModuleUtilsMixin, "estimate_tokens", None):
        return None
    return owner


def _cached_flops(trainer, original, delegates, model, inputs):
    # num_parameters walks the whole model every step: count once per train() (each rebuilds trainer.state).
    owner = _stock_flops_owner(trainer, model, delegates)
    main_input = getattr(owner, "main_input_name", None)
    value = inputs.get(main_input, None) if owner is not None and hasattr(inputs, "get") else None
    if not isinstance(value, torch.Tensor):
        return original(trainer, inputs)
    state = getattr(trainer, "state", None)
    cache = getattr(trainer, "_unsloth_flops_params", None)
    if cache is None or cache[0] is not owner or cache[1] is not state:
        cache = (owner, state, owner.num_parameters(exclude_embeddings = True))
        try:
            trainer._unsloth_flops_params = cache
        except Exception:
            pass
    return 6 * value.numel() * cache[2]


def patch_trainer_flops_list_main_input():
    # Nemotron-3-Nano-Omni's main_input_name is pixel_values, a list of ragged tiles: Trainer's `.numel()` crashes.
    try:
        from transformers import Trainer
    except Exception:
        return
    original = Trainer.__dict__.get("floating_point_ops")
    if original is None or getattr(original, "_unsloth_list_main_input", False):
        return
    delegates = _trainer_flops_delegate()

    @functools.wraps(original)
    def floating_point_ops(self, inputs):
        model = getattr(self, "model", None)
        main_input = getattr(model, "main_input_name", "input_ids")
        # BatchFeature is a UserDict, not a dict.
        value = inputs.get(main_input, None) if hasattr(inputs, "get") else None
        if isinstance(value, (list, tuple)) and hasattr(model, "num_parameters"):
            numel = _list_main_input_numel(value)
            if numel is None:
                return 0
            return 6 * numel * model.num_parameters(exclude_embeddings = True)
        if isinstance(value, torch.Tensor):
            return _cached_flops(self, original, delegates, model, inputs)
        return original(self, inputs)

    floating_point_ops._unsloth_list_main_input = True
    Trainer.floating_point_ops = floating_point_ops
pass
TEMPORARY_PATCHES.append(patch_trainer_flops_list_main_input)


def patch_granitemoe_router_logits_recording():
    # transformers 5.x dropped router_logits from Granite MoE _can_record_outputs, so output_router_logits=True
    # (TRL >= 1.7 default) makes aux_loss an int 0 and the CausalLM forward crashes on `aux_loss.to(...)`.
    try:
        from transformers.utils.output_capturing import OutputRecorder
    except Exception:
        return  # transformers 4.x collects router logits in the decoder loop itself
    for module_name, prefix in (
        ("granitemoe", "GraniteMoe"),
        ("granitemoeshared", "GraniteMoeShared"),
        ("granitemoe_swa", "GraniteMoeSWA"),
        ("granitemoehybrid", "GraniteMoeHybrid"),
    ):
        try:
            module = importlib.import_module(f"transformers.models.{module_name}.modeling_{module_name}")
        except Exception:
            continue
        pretrained = getattr(module, f"{prefix}PreTrainedModel", None)
        # transformers <= 5.5 calls it TopKGating and returns the logits as `logits`.
        router = getattr(module, f"{prefix}TopKRouter", None) or getattr(module, f"{prefix}TopKGating", None)
        recorded = getattr(pretrained, "_can_record_outputs", None)
        if pretrained is None or router is None or not isinstance(recorded, dict) or "router_logits" in recorded:
            continue
        # GraniteMoeSWA returns (router_logits, ...) while the others end with it: read the position off the source.
        try:
            returned = re.findall(r"return ([^\n]+)", inspect.getsource(router.forward))[-1]
            names = [x.strip() for x in returned.split(",")]
            index = names.index("router_logits") if "router_logits" in names else names.index("logits")
        except Exception:
            continue
        pretrained._can_record_outputs = {**recorded, "router_logits": OutputRecorder(router, index = index)}
pass
TEMPORARY_PATCHES.append(patch_granitemoe_router_logits_recording)


def patch_mamba_ssm_chunk_scan_device_guard():
    """`_chunk_scan_fwd_kernel` lacks a device guard, so on multi-GPU device_map it runs
    on cuda:0's stream and races: zero/NaN outputs (NemotronH, Falcon-H1)."""
    import sys
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            return
        if "mamba_ssm.ops.triton.ssd_chunk_scan" not in sys.modules:
            import importlib.util
            if importlib.util.find_spec("mamba_ssm") is None:
                return
        from mamba_ssm.ops.triton import ssd_chunk_scan
    except Exception:
        return
    original = getattr(ssd_chunk_scan, "_chunk_scan_fwd", None)
    if original is None:
        return
    if getattr(original, "_unsloth_device_guarded", False):
        _chunk_scan_fwd = original
    else:
        @functools.wraps(original)
        def _chunk_scan_fwd(cb, x, *args, **kwargs):
            if x.is_cuda and x.device.index != torch.cuda.current_device():
                with torch.cuda.device(x.device):
                    return original(cb, x, *args, **kwargs)
            return original(cb, x, *args, **kwargs)
        _chunk_scan_fwd._unsloth_device_guarded = True

    # ssd_combined (and anything else) bound the function by name at import. Match by
    # origin, not identity: fix_mamba_ssm_float32 reloads ssd_chunk_scan, leaving stale copies.
    for name, module in list(sys.modules.items()):
        if not (name == "mamba_ssm" or name.startswith("mamba_ssm.")):
            continue
        fn = getattr(module, "_chunk_scan_fwd", None)
        if fn is None or fn is _chunk_scan_fwd or getattr(fn, "_unsloth_device_guarded", False):
            continue
        if getattr(fn, "__module__", None) == ssd_chunk_scan.__name__ and \
                getattr(fn, "__name__", None) == "_chunk_scan_fwd":
            setattr(module, "_chunk_scan_fwd", _chunk_scan_fwd)
pass
TEMPORARY_PATCHES.append(patch_mamba_ssm_chunk_scan_device_guard)


def patch_output_collector_for_compiled_submodules():
    # capture_outputs sets the collector eagerly and ContextVar.get graph-breaks compiled hooks: compiled code reads a mirror.
    try:
        from transformers.utils import output_capturing
    except Exception:
        return
    cls = getattr(output_capturing, "CompileableContextVar", None)
    if cls is None or getattr(cls, "_unsloth_eager_mirror", False):
        return
    if not all(hasattr(cls, name) for name in ("get", "set", "reset")):
        return
    original_set, original_reset = cls.set, cls.reset
    import threading
    lock = threading.Lock()

    def refresh(self, active):
        # Mirror only one nested chain on one thread (each set's old_value is the previous value).
        nested = all(active[i][0].old_value is active[i - 1][2] for i in range(1, len(active)))
        if nested and len({tid for _, tid, _ in active}) <= 1 and not self.__dict__.get("_unsloth_eager_unordered"):
            self._unsloth_eager_value = active[-1][2] if active else None
            self._unsloth_eager_single = True
        else:
            self._unsloth_eager_single = False

    @functools.wraps(cls.get)
    def get(self):
        if getattr(self, "compiling", False):
            return self.global_var
        if torch.compiler.is_compiling() and self.__dict__.get("_unsloth_eager_single", True):
            value = self.__dict__.get("_unsloth_eager_value")
            # Nothing set: None everywhere. Else only a thread with an active set (threading.local traces).
            if value is None or getattr(self.__dict__.get("_unsloth_eager_tls"), "depth", 0) > 0:
                return value
        return self.context_var.get()

    @functools.wraps(original_set)
    def set(self, value):
        token = original_set(self, value)
        if token is not None:
            tls = self.__dict__.get("_unsloth_eager_tls")
            if tls is None:
                tls = self.__dict__.setdefault("_unsloth_eager_tls", threading.local())
            tls.depth = getattr(tls, "depth", 0) + 1
            with lock:
                active = self.__dict__.setdefault("_unsloth_eager_active", [])
                active.append((token, threading.get_ident(), value))
                refresh(self, active)
        return token

    @functools.wraps(original_reset)
    def reset(self, token):
        # Reset first: a token from another Context raises here and must leave the mirror untouched.
        result = original_reset(self, token)
        if token is not None:
            tls = self.__dict__.get("_unsloth_eager_tls")
            if tls is not None and getattr(tls, "depth", 0) > 0:
                tls.depth -= 1
            with lock:
                # Tokens are unhashable: match by identity.
                active = self.__dict__.get("_unsloth_eager_active") or []
                for i in range(len(active) - 1, -1, -1):
                    if active[i][0] is token:
                        # Out of order: ContextVar restores token.old_value, which the stack cannot track.
                        if i != len(active) - 1 and self.__dict__.get("_unsloth_eager_single", True):
                            self._unsloth_eager_unordered = True
                        del active[i]
                        break
                refresh(self, active)
        return result

    cls.get, cls.set, cls.reset = get, set, reset
    cls._unsloth_eager_mirror = True
pass
TEMPORARY_PATCHES.append(patch_output_collector_for_compiled_submodules)


_CAPTURE_SEEN = "_unsloth_capture_seen"
_CAPTURE_UNSEEN = object()


def _in_backward():
    try:
        return torch._C._current_graph_task_id() != -1
    except Exception:
        return False
pass


class _TensorStandIn:
    """Held weakly (keeping it would pin every layer's activations); rebuilt with the same metadata if freed."""
    __slots__ = ("ref", "meta")

    def __init__(self, x):
        self.ref = weakref.ref(x)
        self.meta = (tuple(x.shape), tuple(x.stride()), x.dtype, x.device, x.requires_grad)

    def materialize(self):
        x = self.ref()
        if x is not None:
            return x
        shape, stride, dtype, device, requires_grad = self.meta
        return torch.empty_strided(shape, stride, dtype = dtype, device = device).requires_grad_(requires_grad)
pass


def _capture_layout(value):
    return {
        k: [_TensorStandIn(x) if isinstance(x, torch.Tensor) else x for x in v] if type(v) is list else v
        for k, v in value.items()
    }
pass


def _replayed_value(layout):
    return {
        k: [x.materialize() if isinstance(x, _TensorStandIn) else x for x in v] if type(v) is list else v
        for k, v in layout.items()
    }
pass


@contextlib.contextmanager
def _replay_capture_state(var, seen):
    """The recompute runs on the autograd thread after capture_outputs reset, so replay the forward's collector layout."""
    if seen is _CAPTURE_UNSEEN:
        yield
        return
    state = var.__dict__
    missing = object()
    saved = {k: state.get(k, missing) for k in ("_unsloth_eager_value", "_unsloth_eager_single")}
    tls = state.get("_unsloth_eager_tls")
    depth = getattr(tls, "depth", missing) if tls is not None else missing
    if seen is None:
        var._unsloth_eager_value = None
    else:
        layout, seen_depth = seen
        if tls is None:
            import threading
            tls = state.setdefault("_unsloth_eager_tls", threading.local())
        var._unsloth_eager_value = _replayed_value(layout)
        var._unsloth_eager_single = True
        tls.depth = seen_depth
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is missing:
                state.pop(k, None)
            else:
                state[k] = v
        if tls is not None and seen is not None:
            if depth is missing:
                try:
                    del tls.depth
                except AttributeError:
                    pass
            else:
                tls.depth = depth
pass


@contextlib.contextmanager
def output_capture_scratch(owner = None):
    """Eager wrapper around one compiled decoder-layer call: capture hooks append into empty scratch lists.

    A capture hook traced inside the compiled layer (router_logits for the MoE aux loss) appends to the
    collector's list, and Dynamo guards on that list's length, which is the layer index: every layer
    recompiled once and deep MoE models ran into the recompile limit. Inside this context the compiled
    code reads a mirror whose lists start empty on every call; their items are moved to the real lists
    afterwards, in call order. hidden_states keeps the real list (its hook reads the length).
    With `owner`, the layout is recorded on it and replayed for a checkpoint recompute."""
    try:
        from transformers.utils import output_capturing
        var = output_capturing._active_collector
    except Exception:
        yield
        return
    if owner is not None and _in_backward():
        with _replay_capture_state(var, owner.__dict__.get(_CAPTURE_SEEN, _CAPTURE_UNSEEN)):
            yield
        return
    state = getattr(var, "__dict__", {})
    value = state.get("_unsloth_eager_value")
    depth = getattr(state.get("_unsloth_eager_tls"), "depth", 0)
    if not isinstance(value, dict) or not state.get("_unsloth_eager_single", True) or depth <= 0:
        if owner is not None:
            owner.__dict__[_CAPTURE_SEEN] = None if value is None else _CAPTURE_UNSEEN
        yield
        return
    keys = [k for k, v in value.items() if type(v) is list and k != "hidden_states"]
    if not keys:
        if owner is not None:
            owner.__dict__[_CAPTURE_SEEN] = (_capture_layout(value), depth)
        yield
        return
    scratch = dict(value)
    starts = {k: len(value[k]) for k in keys}
    for k in keys:
        scratch[k] = []
    if owner is not None:
        owner.__dict__[_CAPTURE_SEEN] = (_capture_layout(scratch), depth)
    var._unsloth_eager_value = scratch
    try:
        yield
    finally:
        # A nested set / reset inside the call replaced the mirror: leave theirs.
        if var.__dict__.get("_unsloth_eager_value") is scratch:
            var._unsloth_eager_value = value
        # Inserted where the context began: after a nested reset, later hooks append straight to
        # value, and the scratch items were captured before them.
        for k in keys:
            value[k][starts[k]:starts[k]] = scratch[k]
pass


def patch_HiggsAudioV2Embeddings_autocast_dtype():
    # CUDA autocast runs sum() in float32, so masked_scatter gets float32 audio beside bf16 text embeddings and raises.
    try:
        from transformers.models.higgs_audio_v2.modeling_higgs_audio_v2 import HiggsAudioV2Embeddings
    except Exception as e:
        return raise_error("HiggsAudioV2Embeddings", e)
    original_forward = HiggsAudioV2Embeddings.forward
    if getattr(original_forward, "_unsloth_patched", False):
        return

    @functools.wraps(original_forward)
    def forward(self, input_ids):
        return original_forward(self, input_ids).to(self.embed_audio_tokens.weight.dtype)

    forward._unsloth_patched = True
    HiggsAudioV2Embeddings.forward = forward
pass
TEMPORARY_PATCHES.append(patch_HiggsAudioV2Embeddings_autocast_dtype)
