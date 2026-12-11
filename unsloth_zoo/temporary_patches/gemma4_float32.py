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
#
# ============================================================================
# Gemma-4 targeted float32 patches for fp16 (UNSLOTH_FORCE_FLOAT32) training.
#
# Direct analog of the Gemma3 float32 patches in gemma.py. When gemma4 is in
# unsloth_zoo.model_lists.FORCE_FLOAT32, a fp16 request loads bf16 weights,
# down-casts them to fp16, and relies on these per-module patches to keep the
# residual stream in float32 while matmuls run in fp16. Without them fp16 NaNs
# the grad_norm in backward (forward peaks ~350, far below fp16's 65504, so it
# is a backward gradient overflow), and an fp32 RoPE upcast of q/k while v stays
# fp16 makes SDPA raise a dtype mismatch. All three gate on
# UNSLOTH_FORCE_FLOAT32 == "1", so bf16 / fp32 (and fp16 on other archs) are untouched.
#
# Only the precision-sensitive ops upcast (targeted, not a whole-model wrap):
#   * ScaledWordEmbedding -> returns float32, keeping the residual highway fp32.
#   * RMSNorm             -> computes in float32, returns fp16 (clamped); residual
#     adds (fp32 + fp16) stay fp32.
#   * TextAttention       -> q/k/v + scores all float32 (no SDPA mismatch), output
#     down-cast to fp16 for o_proj.
# MLP / MoE experts are already handled by gemma4.py's fp16 overflow clamp plus
# the grouped-GEMM expert forward, so no extra MLP patch is needed here.
# ============================================================================

import os
import ast
import functools
import inspect
import importlib
import linecache
import sys
import threading
import torch
from .common import (
    TEMPORARY_PATCHES,
    logger,
    torch_compile,
    flatten_for_elementwise_norm,
    unwrap_norm_weight,
    publish_to_modeling_module,
)
from .utils import (
    checkpointed_forward_body,
    compile_with_eager_fallback,
    keep_layer_checkpointing,
    other_family_load,
    patch_forced_float32,
    raise_error,
    undo_forced_float32,
)
from .gemma import _linear_boundary_dtype, _to_boundary_dtype, _to_forced_output_dtype

# Mirrors gemma.py: flex dispatch can be turned off globally.
_UNSLOTH_FLEX_ATTENTION_DISABLED = os.environ.get("UNSLOTH_ENABLE_FLEX_ATTENTION", "1") == "0"


def _unsloth_gemma4_ple_cast_input(module, x):
    """Cast at a learned PLE Linear boundary without touching the fp32 carrier."""
    get_base_layer = getattr(module, "get_base_layer", None)
    base_layer = get_base_layer() if callable(get_base_layer) else \
        getattr(module, "base_layer", module)
    weight = getattr(module, "weight", None)
    if weight is None:
        weight = getattr(base_layer, "weight", None)
    if weight is None:
        return x
    quant_state = getattr(weight, "quant_state", None)
    if quant_state is not None:
        return x
    dtype = getattr(weight, "dtype", None)
    if dtype is None or not getattr(dtype, "is_floating_point", False):
        return x
    # Skip sub-2-byte floats (fp8 casts destroy the fp32 carrier); missing itemsize is a no-op.
    if getattr(dtype, "itemsize", 2) < 2:
        return x
    return x if x.dtype == dtype else x.to(dtype)
pass


def _is_gemma4_ple_linear_call(node, attr, argument):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attr
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == argument
    )


def _is_gemma4_ple_fixed_call(node, attr, argument):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attr
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Call)
        and isinstance(node.args[0].func, ast.Name)
        and node.args[0].func.id == "_unsloth_gemma4_ple_cast_input"
        and len(node.args[0].args) == 2
        and isinstance(node.args[0].args[0], ast.Attribute)
        and node.args[0].args[0].attr == attr
        and isinstance(node.args[0].args[0].value, ast.Name)
        and node.args[0].args[0].value.id == "self"
        and isinstance(node.args[0].args[1], ast.Name)
        and node.args[0].args[1].id == argument
    )


def _gemma4_ple_validate(model_cls, method_name, targets):
    """Classifies a PLE method without mutating: ALREADY (marker set or all boundaries cast), PATCH (payload to
    rewrite), DRIFT (unexpected source shape), UNAVAILABLE (cannot introspect); payload only for PATCH."""
    marker = f"_unsloth_ple_dtype_{method_name}_patched"
    if getattr(model_cls, marker, False):
        return "ALREADY", None
    module = sys.modules.get(model_cls.__module__)
    source_file = inspect.getsourcefile(model_cls)
    if module is None or source_file is None:
        return "UNAVAILABLE", None
    module_source = inspect.getsource(module)
    tree = ast.parse(module_source, filename = source_file)
    class_nodes = [x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == model_cls.__name__]
    if len(class_nodes) != 1:
        return "DRIFT", None
    method_nodes = [x for x in class_nodes[0].body if isinstance(x, ast.FunctionDef) and x.name == method_name]
    if len(method_nodes) != 1:
        return "DRIFT", None
    method_node = method_nodes[0]

    raw_calls = {}
    for attr, argument in targets:
        raw = [x for x in ast.walk(method_node) if _is_gemma4_ple_linear_call(x, attr, argument)]
        fixed = [x for x in ast.walk(method_node) if _is_gemma4_ple_fixed_call(x, attr, argument)]
        if not raw and len(fixed) == 1:
            raw_calls[attr] = []
            continue
        if len(raw) != 1 or fixed:
            return "DRIFT", None
        raw_calls[attr] = raw
    if all(not raw_calls[attr] for attr, _ in targets):
        return "ALREADY", None
    return "PATCH", (module, source_file, module_source, method_node, raw_calls)


def _patch_gemma4_ple_dtype_on_method(model_cls, method_name, targets, dry_run = False):
    status, payload = _gemma4_ple_validate(model_cls, method_name, targets)
    if dry_run:
        return status

    marker = f"_unsloth_ple_dtype_{method_name}_patched"
    if status == "ALREADY":
        # Covers both the marker-preset case and "every boundary already cast".
        setattr(model_cls, marker, True)
        return False
    if status in ("DRIFT", "UNAVAILABLE"):
        if status == "DRIFT":
            logger.warning(
                f"Unsloth: Gemma4 PLE dtype patch skipped for "
                f"`{model_cls.__name__}.{method_name}` - the expected source shape was "
                f"not found (transformers source drift). Forced-float32 runs may hit a "
                f"dtype mismatch here until the patch is updated."
            )
        return False

    module, source_file, module_source, method_node, raw_calls = payload
    patched_module_source = module_source
    for attr, argument in targets:
        if not raw_calls[attr]:
            continue
        old = ast.get_source_segment(module_source, raw_calls[attr][0])
        new = f"self.{attr}(_unsloth_gemma4_ple_cast_input(self.{attr}, {argument}))"
        if old is None or patched_module_source.count(old) != 1:
            return False
        patched_module_source = patched_module_source.replace(old, new, 1)

    class PLEInputCast(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            for attr, argument in targets:
                if _is_gemma4_ple_linear_call(node, attr, argument):
                    node.args[0] = ast.copy_location(
                        ast.Call(
                            func = ast.Name(id = "_unsloth_gemma4_ple_cast_input", ctx = ast.Load()),
                            args = [node.func, node.args[0]],
                            keywords = [],
                        ),
                        node.args[0],
                    )
            return node

    method_node.decorator_list = []
    method_node = PLEInputCast().visit(method_node)
    ast.fix_missing_locations(method_node)
    module.__dict__["_unsloth_gemma4_ple_cast_input"] = _unsloth_gemma4_ple_cast_input
    namespace = {}
    exec(compile(ast.Module(body = [method_node], type_ignores = []), source_file, "exec"), module.__dict__, namespace)
    original_body = inspect.unwrap(getattr(model_cls, method_name))
    patched_body = namespace[method_name]
    if original_body.__code__.co_freevars != patched_body.__code__.co_freevars:
        return False
    original_body.__code__ = patched_body.__code__
    linecache.cache[source_file] = (
        len(patched_module_source), None, patched_module_source.splitlines(keepends = True), source_file,
    )
    setattr(model_cls, marker, True)
    return True


def patch_Gemma4PLEInputDtype():
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") != "1": return
    try:
        import transformers.models.gemma4.modeling_gemma4
        Gemma4TextModel = transformers.models.gemma4.modeling_gemma4.Gemma4TextModel
        Gemma4TextDecoderLayer = transformers.models.gemma4.modeling_gemma4.Gemma4TextDecoderLayer
    except Exception as e:
        return raise_error("Gemma4 PLE Linear input dtype", e)
    specs = (
        (Gemma4TextModel, "project_per_layer_inputs",
            (("per_layer_model_projection", "inputs_embeds"),)),
        (Gemma4TextDecoderLayer, "forward",
            (("per_layer_input_gate", "hidden_states"), ("per_layer_projection", "hidden_states"))),
    )
    try:
        # Validate every boundary before mutating any, so a drift in one method can
        # never leave a half-patched model that still crashes at the other boundary.
        statuses = [
            ((cls, method), _patch_gemma4_ple_dtype_on_method(cls, method, targets, dry_run = True))
            for cls, method, targets in specs
        ]
        # Abort all boundaries if any cannot be safely patched (DRIFT) or introspected
        # (UNAVAILABLE), so a per-method failure can never leave a half-patched model.
        if any(status in ("DRIFT", "UNAVAILABLE") for _, status in statuses):
            for (cls, method), status in statuses:
                if status == "DRIFT":
                    logger.warning(
                        f"Unsloth: Gemma4 PLE dtype patch skipped for "
                        f"`{cls.__name__}.{method}` (transformers source drift); skipping "
                        f"all PLE boundaries to avoid a half-patched model."
                    )
            return
        for cls, method, targets in specs:
            _patch_gemma4_ple_dtype_on_method(cls, method, targets)
    except Exception as e:
        return raise_error("Gemma4 PLE Linear input dtype", e)
pass
TEMPORARY_PATCHES.append(patch_Gemma4PLEInputDtype)


def _gemma4_text_variants(class_suffix = None):
    # Unified decoder has no PLE, so the PLE patch stays separate.
    for name, prefix in (("gemma4", "Gemma4"), ("gemma4_unified", "Gemma4Unified")):
        try:
            module = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
            if class_suffix is not None:
                getattr(module, prefix + class_suffix)
        except ImportError:
            continue
        except Exception as e:
            raise_error(f"{prefix} forced-float32 patches", e)
            continue
        yield module, prefix


_GEMMA4_FAMILY = r"(?<![a-z0-9])gemma4"


def _gemma4_skip_or_undo(class_suffix):
    """True when the forced patch must not install; a flag "0" load of this family undoes it first."""
    if other_family_load(_GEMMA4_FAMILY): return True
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") != "0": return False
    for name, prefix in (("gemma4", "Gemma4"), ("gemma4_unified", "Gemma4Unified")):
        # Not imported means never patched; do not import gemma4 for this.
        modeling = sys.modules.get(f"transformers.models.{name}.modeling_{name}")
        undo_forced_float32(getattr(modeling, prefix + class_suffix, None), "forward")
    return True


# Per-thread projection dtype without autocast (float32 on full finetuning), set and restored around the text model and
# each text / vision layer; the RMSNorms inside read it, norms outside (embedders, audio) keep the fp16 output.
_GEMMA4_BOUNDARY = threading.local()
_GEMMA4_RESIDUAL_OUT = "_unsloth_gemma4_residual_out"
_GEMMA4_RESIDUAL_NORMS = ("post_attention_layernorm", "post_feedforward_layernorm", "post_per_layer_input_norm")


def _gemma4_mark_residual_norms(layer):
    if os.environ.get("UNSLOTH_GEMMA4_FP32_POST_NORM", "1") == "0": return
    for name in _GEMMA4_RESIDUAL_NORMS:
        norm = getattr(layer, name, None)
        if isinstance(norm, torch.nn.Module):
            norm.__dict__[_GEMMA4_RESIDUAL_OUT] = True
pass


def patch_Gemma4TextScaledWordEmbedding():
    if _gemma4_skip_or_undo("TextScaledWordEmbedding"): return

    def forward(self, input_ids: torch.Tensor):
        input_embeds = torch.nn.functional.embedding(
            input_ids,
            weight = self.weight,
            padding_idx = self.padding_idx,
        )
        # float32 residual stream (embed_scale ~ sqrt(hidden_size))
        return input_embeds.to(torch.float32) * self.embed_scale.to(torch.float32)
    pass
    for module, prefix in _gemma4_text_variants("TextScaledWordEmbedding"):
        patch_forced_float32(getattr(module, prefix + "TextScaledWordEmbedding"), "forward", forward, fullgraph = True)
pass
TEMPORARY_PATCHES.append(patch_Gemma4TextScaledWordEmbedding)


# Clamp bound so a large residual never becomes inf on the cast back; module-level keeps torch.finfo out of the graph.
_GEMMA4_FP16_MAX = float(torch.finfo(torch.float16).max)


# gemma-4-E2B has 504 RMSNorms sharing one code object, so Dynamo caches the product of guard axes; a pure tensor kernel
# drops with_scale (own kernel), width (Tensor view) and rank (2D).
def _gemma4_rms_norm_scaled(hidden_states_2d, weight_1d, eps):
    x_fp32 = hidden_states_2d.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim = True)
    normed_fp32 = x_fp32 * torch.pow(variance + eps, -0.5)
    normed_fp32 = normed_fp32 * weight_1d.to(torch.float32)
    return torch.clamp(normed_fp32, min = -_GEMMA4_FP16_MAX, max = _GEMMA4_FP16_MAX).to(torch.float16)
pass

# Not a bare decorator: under `fullgraph = True` cache exhaustion raises, and only this wrapper latches to eager instead of aborting the run.
_gemma4_rms_norm_scaled = compile_with_eager_fallback(_gemma4_rms_norm_scaled, "Gemma4RMSNorm.forward (scaled)")


def _gemma4_rms_norm_unscaled(hidden_states_2d, eps):
    x_fp32 = hidden_states_2d.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim = True)
    normed_fp32 = x_fp32 * torch.pow(variance + eps, -0.5)
    return torch.clamp(normed_fp32, min = -_GEMMA4_FP16_MAX, max = _GEMMA4_FP16_MAX).to(torch.float16)
pass

_gemma4_rms_norm_unscaled = compile_with_eager_fallback(_gemma4_rms_norm_unscaled, "Gemma4RMSNorm.forward (unscaled)")


def _gemma4_rms_norm_scaled_float32(hidden_states_2d, weight_1d, eps):
    x_fp32 = hidden_states_2d.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim = True)
    return x_fp32 * torch.pow(variance + eps, -0.5) * weight_1d.to(torch.float32)
pass

_gemma4_rms_norm_scaled_float32 = compile_with_eager_fallback(
    _gemma4_rms_norm_scaled_float32, "Gemma4RMSNorm.forward (scaled, float32)",
)


def _gemma4_rms_norm_unscaled_float32(hidden_states_2d, eps):
    x_fp32 = hidden_states_2d.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim = True)
    return x_fp32 * torch.pow(variance + eps, -0.5)
pass

_gemma4_rms_norm_unscaled_float32 = compile_with_eager_fallback(
    _gemma4_rms_norm_unscaled_float32, "Gemma4RMSNorm.forward (unscaled, float32)",
)


def patch_Gemma4RMSNorm():
    if _gemma4_skip_or_undo("RMSNorm"): return

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor: # fp32 (residual) or fp16 (sub-layer)
        # Gemma4 scales by `weight` directly (no 1.0 + weight) and only when
        # with_scale. `self` is read in eager, so it never reaches the kernel's guards.
        hidden_states_2d, shape = flatten_for_elementwise_norm(hidden_states)
        # Full finetuning keeps float32, else the final norm hands fp16 to a float32 lm_head ("Half != float").
        # Residual post-norms return float32: their output gradient is the residual gradient, which overflows fp16.
        boundary = getattr(_GEMMA4_BOUNDARY, "dtype", None)
        to_float32 = (boundary == torch.float32 or self.__dict__.get(_GEMMA4_RESIDUAL_OUT, False)) \
            and not torch.is_autocast_enabled(hidden_states.device.type)
        # transformers >= 5.25 stores it as `variance_epsilon`; earlier releases as `eps`.
        eps = self.__dict__.get("variance_epsilon", None)
        if eps is None:
            eps = self.eps
        if self.with_scale:
            kernel = _gemma4_rms_norm_scaled_float32 if to_float32 else _gemma4_rms_norm_scaled
            normed = kernel(hidden_states_2d, unwrap_norm_weight(self.weight), eps)
        else:
            kernel = _gemma4_rms_norm_unscaled_float32 if to_float32 else _gemma4_rms_norm_unscaled
            normed = kernel(hidden_states_2d, eps)
        return normed.reshape(shape)
    pass
    # No `fullgraph`: the kernels are the compiled units; compiling this wrapper too
    # would put `self` back into the guards. Dynamo inlines it anyway when a caller is
    # compiled.
    for module, prefix in _gemma4_text_variants("RMSNorm"):
        publish_to_modeling_module(
            module,
            flatten_for_elementwise_norm = flatten_for_elementwise_norm,
            unwrap_norm_weight = unwrap_norm_weight,
            _gemma4_rms_norm_scaled = _gemma4_rms_norm_scaled,
            _gemma4_rms_norm_unscaled = _gemma4_rms_norm_unscaled,
            _gemma4_rms_norm_scaled_float32 = _gemma4_rms_norm_scaled_float32,
            _gemma4_rms_norm_unscaled_float32 = _gemma4_rms_norm_unscaled_float32,
            _GEMMA4_BOUNDARY = _GEMMA4_BOUNDARY,
            _GEMMA4_RESIDUAL_OUT = _GEMMA4_RESIDUAL_OUT,
        )
        patch_forced_float32(getattr(module, prefix + "RMSNorm"), "forward", forward, match_level = "relaxed")
pass
TEMPORARY_PATCHES.append(patch_Gemma4RMSNorm)


def patch_Gemma4ClippableLinear():
    """Cast the fp16 norm output to the Linear's dtype (fp32 on full finetuning; identity on LoRA)."""
    if _gemma4_skip_or_undo("ClippableLinear"): return
    for module, prefix in _gemma4_text_variants("ClippableLinear"):
        publish_to_modeling_module(
            module,
            _linear_boundary_dtype = _linear_boundary_dtype,
            _to_boundary_dtype = _to_boundary_dtype,
        )

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            hidden_states = _to_boundary_dtype(hidden_states, _linear_boundary_dtype(self, "linear"))
            if self.use_clipped_linears:
                hidden_states = torch.clamp(hidden_states, self.input_min, self.input_max)

            hidden_states = self.linear(hidden_states)

            if self.use_clipped_linears:
                hidden_states = torch.clamp(hidden_states, self.output_min, self.output_max)

            return hidden_states
        pass
        patch_forced_float32(getattr(module, prefix + "ClippableLinear"), "forward", forward, match_level = "relaxed")
pass
TEMPORARY_PATCHES.append(patch_Gemma4ClippableLinear)


def _gemma4_native_bf16(device = None):
    """bfloat16 in hardware (sm80+, ROCm) on `device` (default: current). torch.cuda.is_bf16_supported() also counts
    T4's emulation. None when the capability query fails: unknown, so callers must not read it as "no bfloat16"."""
    try:
        if not torch.cuda.is_available():
            return False
        if torch.version.hip:
            return True
        return torch.cuda.get_device_capability(device)[0] >= 8
    except Exception:
        return None


def _patch_gemma4_text_attention(module, prefix):
    apply_rotary_pos_emb = module.apply_rotary_pos_emb
    ALL_ATTENTION_FUNCTIONS = module.ALL_ATTENTION_FUNCTIONS
    scaled_dot_product_attention = torch.nn.functional.scaled_dot_product_attention
    scaled_dot_product_attention = torch.compiler.disable(scaled_dot_product_attention, recursive = True)
    from .gemma4_banded_attention import _packed_document_sdpa
    from .sdpa_gqa import make_gqa_sdpa
    gqa_sdpa = make_gqa_sdpa(scaled_dot_product_attention)
    # Eager: the mask check syncs to host.
    packed_document_sdpa = torch.compiler.disable(_packed_document_sdpa, recursive = True)
    packed_documents = os.environ.get("UNSLOTH_GEMMA4_PACKED_DOCUMENTS", "1") != "0"
    # float16 SDPA operands (kernels accumulate in float32): T4 578 -> 744 tok/s. Off: UNSLOTH_GEMMA4_FP16_SDPA=0.
    # Non-bf16 GPUs only: bf16 cards keep float32 to stay off cuDNN (B200 cuDNN 9.24: NaN dq at hd256 + mask).
    # Per card, read from the operands' device at call time: a mixed host (sm80+ current card, Gemma 4 on a T4) must not
    # take the current card's answer. Decided once here, so the forward only indexes a tuple.
    fp16_sdpa_env = os.environ.get("UNSLOTH_GEMMA4_FP16_SDPA", "1") != "0"
    try:
        n_cards = torch.cuda.device_count() if fp16_sdpa_env and torch.cuda.is_available() else 0
    except Exception:
        n_cards = 0
    # A card whose capability query failed keeps float32 (`is False`, not `not`): float16 on sm80+ lands on cuDNN.
    fp16_sdpa_cards = tuple(_gemma4_native_bf16(index) is False for index in range(n_cards))
    fp16_sdpa = any(fp16_sdpa_cards)

    def forward(
        self,
        hidden_states,
        position_embeddings = None,
        attention_mask = None,
        shared_kv_states = None,
        past_key_values = None,
        **kwargs,
    ):
        # Shared-KV carrier for 5.5.0-5.5.1 (no native shared_kv_states); a no-op for 31B / 26B-A4B where num_kv_shared_layers == 0 and no carrier is attached.
        carrier = getattr(self, "_unsloth_shared_kv_carrier", None)
        if carrier is not None and past_key_values is None:
            past_key_values = carrier

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        cos, sin = position_embeddings
        cos = cos.to(torch.float32)
        sin = sin.to(torch.float32)

        # Published for the RMSNorms after this layer: fp16 norm output meets fp32 projections on full finetuning.
        boundary = None if torch.is_autocast_enabled(hidden_states.device.type) else \
            _linear_boundary_dtype(self, "q_proj")
        _GEMMA4_BOUNDARY.dtype = boundary
        hidden_states = _to_boundary_dtype(hidden_states, boundary)

        # q: fp16 proj -> fp16 q_norm -> float32 -> RoPE (float32) -> (b, h, q, d)
        query_states = self.q_proj(hidden_states).view(hidden_shape)
        query_states = self.q_norm(query_states).to(torch.float32)
        query_states = apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim = 2)
        query_states = query_states.transpose(1, 2).contiguous()

        if self.is_kv_shared_layer and shared_kv_states is not None:
            # Native shared-KV (5.5.2+): dict keyed by layer_type, read even with a cache (sliding caches forget past
            # the window); shared layers have no k/v projections, so this branch must win.
            key_states, value_states = shared_kv_states[self.layer_type]
            key_states = key_states.to(query_states.device, torch.float32)
            value_states = value_states.to(query_states.device, torch.float32)
        elif self.is_kv_shared_layer and past_key_values is not None:
            key_states, value_states = past_key_values.shared_layers[self.kv_shared_layer_index]
            key_states = key_states.to(query_states.device, torch.float32)
            value_states = value_states.to(query_states.device, torch.float32)
        else:
            key_states = self.k_proj(hidden_states).view(hidden_shape)
            # attention_k_eq_v global layers have v_proj None, so value shares the raw k_proj output, taken before k_norm and RoPE rebind key_states.
            value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states

            key_states = self.k_norm(key_states).to(torch.float32)
            key_states = apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim = 2)
            key_states = key_states.transpose(1, 2).contiguous()

            value_states = self.v_norm(value_states).to(torch.float32)
            value_states = value_states.transpose(1, 2).contiguous()

        if past_key_values is not None and not self.is_kv_shared_layer:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
        if getattr(self, "store_full_length_kv", False):
            if shared_kv_states is not None:
                # Native producer stores unconditionally (the dict is passed every call).
                shared_kv_states[self.layer_type] = key_states, value_states
            elif past_key_values is not None:
                if not hasattr(past_key_values, "shared_layers"):
                    past_key_values.shared_layers = {}
                past_key_values.shared_layers[self.layer_idx] = key_states, value_states

        # Core attention in float32. Gemma4 uses scaling = 1.0 (QK-norm bakes the scale in).
        attn_impl = getattr(self.config, "_attn_implementation", "sdpa") or "sdpa"
        if attn_impl == "flex_attention" and _UNSLOTH_FLEX_ATTENTION_DISABLED:
            attn_impl = "sdpa"
        attention_interface = None
        if attn_impl not in ("sdpa", "eager"):
            try:
                attention_interface = ALL_ATTENTION_FUNCTIONS[attn_impl]
            except KeyError:
                attention_interface = None  # unknown backend -> raw SDPA below
        attn_weights = None

        if attn_impl == "eager":
            # Mirror upstream eager (additive mask, fp32 softmax) and return weights.
            g = getattr(self, "num_key_value_groups", 1) or 1
            k_r = key_states.repeat_interleave(g, dim = 1) if g != 1 else key_states
            v_r = value_states.repeat_interleave(g, dim = 1) if g != 1 else value_states
            attn_weights = torch.matmul(query_states, k_r.transpose(2, 3)) * self.scaling
            if attention_mask is not None:
                m = attention_mask[..., : k_r.shape[-2]]
                if m.dtype == torch.bool:
                    m = torch.zeros_like(attn_weights).masked_fill_(~m, torch.finfo(torch.float32).min)
                attn_weights = attn_weights + m.to(torch.float32)
            attn_weights = torch.nn.functional.softmax(attn_weights, dim = -1)
            attn_weights = torch.nn.functional.dropout(
                attn_weights, p = self.attention_dropout if self.training else 0.0, training = self.training,
            )
            attn_output = torch.matmul(attn_weights, v_r).transpose(1, 2)
        elif attention_interface is not None:
            # Registered backend owns mask semantics: pass the upstream mask (2-D padding for FA,
            # BlockMask for flex); flash needs fp16 (fp32 accumulate), flex handles fp32.
            q, k, v = query_states, key_states, value_states
            if attn_impl != "flex_attention":
                q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
            attn_output, attn_weights = attention_interface(
                self,
                q,
                k,
                v,
                attention_mask,
                dropout = self.attention_dropout if self.training else 0.0,
                scaling = self.scaling,
                sliding_window = getattr(self, "sliding_window", None),
                **kwargs,
            )  # returns (b, q, h, d), already transposed
        else:
            attn_mask = attention_mask
            sdpa_dtype = torch.float16 if (
                fp16_sdpa and query_states.is_cuda and query_states.dtype == torch.float32
                and fp16_sdpa_cards[query_states.device.index]
                and not (self.training and self.attention_dropout)
            ) else torch.float32
            if isinstance(attn_mask, torch.Tensor) and attn_mask.dtype != torch.bool:
                attn_mask = attn_mask.to(torch.float32)
                if sdpa_dtype is torch.float16:
                    # No clamp: masked entries must become -inf, else fully masked rows attend instead of returning 0.
                    attn_mask = attn_mask.to(torch.float16)
            if sdpa_dtype is torch.float16:
                query_states = query_states.to(torch.float16)
                key_states = key_states.to(torch.float16)
                value_states = value_states.to(torch.float16)
            is_causal = attn_mask is None and query_states.shape[2] > 1 and getattr(self, "is_causal", True)
            attn_output = None
            if (
                kwargs.get("packed_seq_lengths", None) is not None
                and attn_mask is not None
                and not (self.training and self.attention_dropout)
                and getattr(self, "is_causal", True)
                and packed_documents
            ):
                attn_output = packed_document_sdpa(
                    query_states,
                    key_states,
                    value_states,
                    attn_mask,
                    kwargs["packed_seq_lengths"],
                    getattr(self, "sliding_window", None),
                    self.scaling,
                    getattr(self, "num_key_value_groups", 1) or 1,
                )
            if attn_output is None:
                attn_output = gqa_sdpa(
                    query_states,
                    key_states,
                    value_states,
                    attn_mask,
                    self.attention_dropout if self.training else 0.0,
                    is_causal,
                    self.scaling,
                    getattr(self, "num_key_value_groups", 1) or 1,
                )
            attn_output = attn_output.transpose(1, 2)  # (b, h, q, d) -> (b, q, h, d)

        # (b, q, h, d) -> (b, q, h*d), down-cast to fp16 for o_proj.
        attn_output = attn_output.contiguous().reshape(*input_shape, -1)
        # Match o_proj's dtype (fp32 on full finetuning); 4bit / unknown weights stay fp16.
        if torch.is_autocast_enabled(attn_output.device.type):
            attn_output = attn_output.to(torch.float16)
        else:
            attn_output = _to_forced_output_dtype(attn_output, _linear_boundary_dtype(self, "o_proj"))
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights
    pass
    # force=True since gemma4's carrier wrapper (*args, **kwargs) fails a signature check.
    patch_forced_float32(getattr(module, prefix + "TextAttention"), "forward", forward, force = True, match_level = "relaxed")
pass


def patch_Gemma4TextAttention():
    if _gemma4_skip_or_undo("TextAttention"): return
    for module, prefix in _gemma4_text_variants("TextAttention"):
        _patch_gemma4_text_attention(module, prefix)
pass
TEMPORARY_PATCHES.append(patch_Gemma4TextAttention)


def _gemma4_layer_boundary(layer):
    attn = getattr(layer, "self_attn", None)
    q_proj = getattr(attn, "q_proj", None)
    if hasattr(q_proj, "linear"):  # vision attention: Gemma4ClippableLinear
        return _linear_boundary_dtype(q_proj, "linear")
    return _linear_boundary_dtype(attn, "q_proj")


def _gemma4_model_boundary(model):
    layers = getattr(model, "layers", None)
    return _gemma4_layer_boundary(layers[0]) if layers is not None and len(layers) else None


def patch_Gemma4TextDecoderLayerBoundary():
    # Scoped to each forward and restored on exit, so a checkpoint recomputation picks the same norm kernel and norms
    # outside the scopes never see a stale float32 (CheckpointError, or float32 into an fp16 projector).
    if other_family_load(_GEMMA4_FAMILY): return
    scopes = (
        ("TextModel", _gemma4_model_boundary),
        ("TextDecoderLayer", _gemma4_layer_boundary),
        ("VisionEncoderLayer", _gemma4_layer_boundary),
    )
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "0":
        # A flag "0" load undoes it, as _gemma4_skip_or_undo does for the stashed patches.
        for name, prefix in (("gemma4", "Gemma4"), ("gemma4_unified", "Gemma4Unified")):
            modeling = sys.modules.get(f"transformers.models.{name}.modeling_{name}")
            for suffix, _ in scopes:
                cls = getattr(modeling, prefix + suffix, None)
                if cls is not None and getattr(cls.forward, "_unsloth_gemma4_boundary", False):
                    cls.forward = getattr(cls.forward, "_unsloth_gemma4_stock", None) or cls.forward.__wrapped__
        return
    for suffix, boundary_of in scopes:
        for module, prefix in _gemma4_text_variants():
            cls = getattr(module, prefix + suffix, None)
            if cls is None: continue
            stock = cls.forward
            if getattr(stock, "_unsloth_gemma4_boundary", False):
                continue
            # Wrap the body under transformers >= 5.23's checkpoint wrapper, then wrap the class again: wrapping the
            # wrapper turned checkpointing off (E2B LoRA kept every activation, 27 GB instead of 10 GB).
            original = checkpointed_forward_body(stock)

            def forward(self, *args, _unsloth_original = original, _unsloth_boundary_of = boundary_of,
                        _unsloth_text_layer = suffix == "TextDecoderLayer", **kwargs):
                if _unsloth_text_layer and "_unsloth_gemma4_marked" not in self.__dict__:
                    _gemma4_mark_residual_norms(self)
                    self.__dict__["_unsloth_gemma4_marked"] = True
                previous = getattr(_GEMMA4_BOUNDARY, "dtype", None)
                autocast = torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu")
                _GEMMA4_BOUNDARY.dtype = None if autocast else _unsloth_boundary_of(self)
                try:
                    return _unsloth_original(self, *args, **kwargs)
                finally:
                    _GEMMA4_BOUNDARY.dtype = previous
            pass
            forward._unsloth_gemma4_boundary = True
            forward._unsloth_gemma4_stock = stock
            forward.__wrapped__ = original
            cls.forward = forward
            keep_layer_checkpointing(cls, "forward", stock)
pass
TEMPORARY_PATCHES.append(patch_Gemma4TextDecoderLayerBoundary)


def patch_Gemma4UnifiedVisionEmbedder():
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") != "1": return
    try:
        module = importlib.import_module("transformers.models.gemma4_unified.modeling_gemma4_unified")
        cls = module.Gemma4UnifiedVisionEmbedder
    except ImportError:
        return
    if getattr(cls, "_unsloth_vision_fp32_patched", False): return
    original_init = cls.__init__
    original_forward = cls.forward

    # wraps: the compiler reads inspect.getsource(cls.forward); keep it seeing upstream's.
    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._unsloth_vision_fp32 = os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1"
        if self._unsloth_vision_fp32:
            # OCR patches overflow fp16 before patch_ln2 normalizes them; keep this block fp32.
            for name in ("patch_ln1", "patch_dense", "patch_ln2", "pos_norm"):
                getattr(self, name)._pre_set_compute_dtype = torch.float32

    # *args/**kwargs: newer transformers added `return_dict` to this forward.
    @functools.wraps(original_forward)
    def forward(self, pixel_values, *args, **kwargs):
        if not getattr(self, "_unsloth_vision_fp32", False):
            return original_forward(self, pixel_values, *args, **kwargs)
        with torch.autocast(device_type = pixel_values.device.type, enabled = False):
            return original_forward(self, pixel_values, *args, **kwargs)

    cls.__init__ = __init__
    cls.forward = forward
    cls._unsloth_vision_fp32_patched = True
pass
TEMPORARY_PATCHES.append(patch_Gemma4UnifiedVisionEmbedder)
