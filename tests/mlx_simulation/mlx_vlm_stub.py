# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


from __future__ import annotations

import dataclasses
import math
import sys
import types


def stream_generate(model, processor, prompt, image=None, *args, **kwargs):
    from .mlx_helpers.stream_generate import vlm_stream_generate
    yield from vlm_stream_generate(model, processor, prompt, image, *args, **kwargs)


def generate_step(*args, **kwargs):
    raise NotImplementedError("mlx-shim: mlx_vlm.generate_step not implemented")


def load(*args, **kwargs):
    raise NotImplementedError(
        "mlx-shim: mlx_vlm.load not implemented; PR-B's tests assert this is "
        "NOT called by Unsloth. If you hit this, Unsloth dispatch is broken."
    )


def _pkg(name):
    m = types.ModuleType(name)
    m.__path__ = []
    return m


utils_module = _pkg("mlx_vlm.utils")
utils_module.MODEL_REMAPPING = {}


def _skip_multimodal_module(*args, **kwargs):
    return False


def _vlm_load_config(*args, **kwargs):
    return {}


def _prepare_inputs(*args, **kwargs):
    return {}


def _process_image(image, *args, **kwargs):
    return image


utils_module.skip_multimodal_module = _skip_multimodal_module
utils_module.load_config = _vlm_load_config
utils_module.prepare_inputs = _prepare_inputs
utils_module.process_image = _process_image

prompt_utils_module = _pkg("mlx_vlm.prompt_utils")
models_module = _pkg("mlx_vlm.models")
chat_module = _pkg("mlx_vlm.chat")
generate_module = _pkg("mlx_vlm.generate")

generate_diffusion_module = _pkg("mlx_vlm.generate.diffusion")
generate_diffusion_module.is_diffusion_model = lambda model, kwargs=None: False

# Concrete because the engine inspects these signatures.
generate_ar_module = _pkg("mlx_vlm.generate.ar")


@dataclasses.dataclass
class _BatchResponse:
    uid: int
    token: int
    token_logprob: float
    finish_reason: object = None
    top_logprobs: object = None


def _sample_with_positions(sampler, logprobs, row_ids=None, positions=None):
    raise NotImplementedError("mlx-shim: sampling not implemented")


class _PromptProcessingBatch:
    def generate(self):
        return _sample_with_positions(None, None, row_ids=self.uids, positions=self.positions)


class _GenerationBatch:
    Response = _BatchResponse

    def _step(self):
        return _sample_with_positions(None, None, row_ids=self.uids, positions=self.positions)


class _BatchGenerator:
    def __init__(self, model, processor, max_tokens=256, stop_tokens=None,
                 sampler=None, completion_batch_size=32, prefill_batch_size=8,
                 prefill_step_size=512, prompt_cache=None, kv_bits=None,
                 kv_group_size=64, kv_quant_scheme=None, quantized_kv_start=0,
                 compute_logprobs=False, top_logprobs_k=0, logits_processors=None,
                 stream=None, apc_manager=None, draft_model=None, draft_kind=None,
                 draft_block_size=None, greedy_sampling=False):
        self._prompt_batch, self._generation_batch = None, None
        self.kwargs = {
            "kv_bits": kv_bits, "kv_group_size": kv_group_size,
            "kv_quant_scheme": kv_quant_scheme,
            "quantized_kv_start": quantized_kv_start,
        }

    def insert(self, prompts, max_tokens=None, prompt_kwargs=None,
               logits_processors=None, thinking_budget_criteria=None):
        raise NotImplementedError("mlx-shim: BatchGenerator.insert not implemented")

    def next(self):
        raise NotImplementedError("mlx-shim: BatchGenerator.next not implemented")

    def remove(self, uid):
        raise NotImplementedError("mlx-shim: BatchGenerator.remove not implemented")

    def _build_mixed_prompt_batch(self, sequences):
        raise NotImplementedError("mlx-shim: BatchGenerator._build_mixed_prompt_batch not implemented")

    def close(self):
        pass


_SEQUENCE_ALIGNED_PROMPT_KWARGS = frozenset({
    "attention_mask", "decoder_inputs_embeds", "deepstack_visual_embeds", "visual_pos_masks",
    "per_layer_inputs", "full_text_row_masked_out_mask", "position_ids", "pos_hw",
    "mm_token_type_ids", "token_type_ids",
})


def _split_prompt_kwargs_per_row(prompt_kwargs, batch_size):
    raise NotImplementedError("mlx-shim: _split_prompt_kwargs_per_row not implemented")


def _merge_prefill_prompt_kwargs(prompt_kwargs_list, input_ids):
    raise NotImplementedError("mlx-shim: _merge_prefill_prompt_kwargs not implemented")


def _chunked_prefill_enabled(model, *, input_ids=None, **kwargs):
    raise NotImplementedError("mlx-shim: _chunked_prefill_enabled not implemented")


def turboquant_enabled(bits, scheme=None):
    if bits is None:
        return False
    if scheme == "turboquant":
        return True
    bits = float(bits)
    return not math.isclose(bits, round(bits), abs_tol=1e-6)


# The engine uses BatchGenerator's __module__ to find private helpers.
_BatchGenerator.__module__ = "mlx_vlm.generate.ar"
turboquant_enabled.__module__ = "mlx_vlm.generate.ar"

generate_ar_module.BatchGenerator = _BatchGenerator
generate_ar_module.GenerationBatch = _GenerationBatch
generate_ar_module.PromptProcessingBatch = _PromptProcessingBatch
generate_ar_module.turboquant_enabled = turboquant_enabled
generate_module.BatchGenerator = _BatchGenerator
generate_module.turboquant_enabled = turboquant_enabled
for _name in ("_SEQUENCE_ALIGNED_PROMPT_KWARGS", "_split_prompt_kwargs_per_row",
              "_merge_prefill_prompt_kwargs", "_chunked_prefill_enabled"):
    setattr(generate_ar_module, _name, globals()[_name])
    setattr(generate_module, _name, globals()[_name])

# mlx_vlm.kv_quant only exists from 0.6.12, so it stays absent.
turboquant_module = _pkg("mlx_vlm.turboquant")
turboquant_module.turboquant_enabled = turboquant_enabled

# Not _pkg: a __path__ would auto-create the absent should_quantize_kv_layer.
models_cache_module = types.ModuleType("mlx_vlm.models.cache")
_CACHE_ABSENT_BEFORE_0_6_6 = ("should_quantize_kv_layer",)


def _models_cache_getattr(name):
    from .mlx_stub import _Noop
    if name in _CACHE_ABSENT_BEFORE_0_6_6 or (
            name.startswith("__") and name.endswith("__")):
        raise AttributeError(name)
    return _Noop(f"mlx_vlm.models.cache.{name}")


models_cache_module.__getattr__ = _models_cache_getattr
server_module = _pkg("mlx_vlm.server")
evals_module = _pkg("mlx_vlm.evals")
evals_utils_module = _pkg("mlx_vlm.evals.utils")


__path__ = []


# A _Noop kv_quant would make every scheme name look unknown.
_ABSENT_BEFORE_0_6_12 = ("kv_quant",)


def __getattr__(name):
    from .mlx_stub import _Noop
    if name in _ABSENT_BEFORE_0_6_12 or (
            name.startswith("__") and name.endswith("__")):
        raise AttributeError(name)
    return _Noop(f"mlx_vlm.{name}")


def inject_into_sys_modules():
    this = sys.modules[__name__]
    this.utils = utils_module
    this.prompt_utils = prompt_utils_module
    this.models = models_module
    this.chat = chat_module
    this.generate = generate_module
    this.server = server_module
    this.evals = evals_module
    this.turboquant = turboquant_module
    models_module.cache = models_cache_module
    evals_module.utils = evals_utils_module
    generate_module.ar = generate_ar_module
    generate_module.diffusion = generate_diffusion_module
    sys.modules.update({
        "mlx_vlm": this,
        "mlx_vlm.utils": utils_module,
        "mlx_vlm.prompt_utils": prompt_utils_module,
        "mlx_vlm.models": models_module,
        "mlx_vlm.chat": chat_module,
        "mlx_vlm.generate": generate_module,
        "mlx_vlm.generate.ar": generate_ar_module,
        "mlx_vlm.generate.diffusion": generate_diffusion_module,
        "mlx_vlm.turboquant": turboquant_module,
        "mlx_vlm.models.cache": models_cache_module,
        # None makes the import raise ImportError.
        "mlx_vlm.kv_quant": None,
        "mlx_vlm.server": server_module,
        "mlx_vlm.evals": evals_module,
        "mlx_vlm.evals.utils": evals_utils_module,
    })
