# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Experts stay in bitsandbytes 4-bit on the CPU, decoded one at a time in forward and backward."""

import contextlib
import copy
import functools
import inspect
import os
import re

import torch

__all__ = ["load_4bit_experts", "unpack_4bit_experts", "is_4bit_stack", "decode_expert", "per_expert_targets",
           "fuse_per_expert_entries", "FusedExpertsSource", "use_rows_for_16bit_experts"]

_STACKS = ("gate_up_proj", "down_proj")
_AUX_SUFFIXES = (".nested_absmax", ".nested_quant_map", ".quant_map", ".absmax",
                 ".quant_state.bitsandbytes__nf4", ".quant_state.bitsandbytes__fp4")
# bitsandbytes stores one second-level scale per 256 scales (double quantization).
_NESTED_BLOCK = 256


def is_4bit_stack(param):
    """_original_shape holds the logical (experts, rows, columns); the data is packed bytes."""
    return (type(param).__name__ == "Params4bit" and getattr(param, "quant_state", None) is not None
            and len(getattr(param, "_original_shape", None) or ()) == 3)


def _scales(state, start, stop):
    """float32 scales [start, stop) of a 4-bit tensor, decoding only the second-level blocks they are in."""
    if not getattr(state, "nested", False):
        return state.absmax[start:stop].float().contiguous()
    from bitsandbytes.functional import QuantState, dequantize_blockwise
    first, last = start // _NESTED_BLOCK, -(-stop // _NESTED_BLOCK)
    nested = state.state2
    part = state.absmax[first * _NESTED_BLOCK : last * _NESTED_BLOCK].contiguous()
    table = QuantState(absmax = nested.absmax[first:last].contiguous(), shape = part.shape, code = nested.code,
                       blocksize = nested.blocksize, dtype = nested.dtype)
    scales = dequantize_blockwise(part, table).float() + state.offset
    return scales[start - first * _NESTED_BLOCK : stop - first * _NESTED_BLOCK].contiguous()


def decode_expert(weight, expert, dtype = None):
    """One expert as a dense (rows, columns) tensor, bit-identical to decoding the whole stack."""
    if not is_4bit_stack(weight):
        return weight[expert] if dtype is None else weight[expert].to(dtype)
    from bitsandbytes.functional import QuantState, dequantize_4bit
    state = weight.quant_state
    shape = tuple(weight._original_shape)
    if not 0 <= expert < shape[0]:
        raise IndexError(f"expert {expert} of a stack of {shape[0]}")
    parts = getattr(weight, "_unsloth_expert_states", None)
    flat = weight.data.reshape(-1)
    per_element = 2 * flat.element_size()
    per_expert = shape[1] * shape[2]
    if parts is not None:
        # Stored one tensor per expert: each keeps its own double quantized scales.
        start, dense = expert * (per_expert // per_element), []
        for part in parts[expert]:
            count = part.shape.numel() // per_element
            dense.append(dequantize_4bit(flat[start : start + count].unsqueeze(-1), part).reshape(part.shape))
            start += count
        out = dense[0] if len(dense) == 1 else torch.cat(dense)
    elif per_expert % state.blocksize or per_expert % per_element:
        # Experts not on a block boundary: decode the stack and take the slice.
        out = dequantize_4bit(weight.data, state).reshape(shape)[expert]
    else:
        blocks, count = per_expert // state.blocksize, per_expert // per_element
        one = QuantState(absmax = _scales(state, expert * blocks, (expert + 1) * blocks), shape = torch.Size(shape[1:]),
                         code = state.code, blocksize = state.blocksize, quant_type = state.quant_type,
                         dtype = state.dtype)
        out = dequantize_4bit(flat[expert * count : (expert + 1) * count].unsqueeze(-1), one).reshape(shape[1:])
    return out if dtype is None else out.to(dtype)


def _stack_shape(weight):
    """(experts, rows, columns)"""
    return tuple(weight._original_shape) if is_4bit_stack(weight) else tuple(weight.shape)


def _spans(counts):
    start = 0
    for expert, count in enumerate(counts):
        if count:
            yield expert, start, start + count
        start += count


class _FrozenExperts(torch.autograd.Function):
    """rows @ expert.T (+ addend) for rows sorted by expert. Only the frozen weight is kept for the backward."""

    @staticmethod
    def forward(ctx, rows, weight, counts, addend):
        ctx.weight, ctx.counts = weight, counts
        out = rows.new_empty(rows.shape[0], _stack_shape(weight)[1])
        for expert, start, stop in _spans(counts):
            dense = decode_expert(weight, expert, rows.dtype).t()
            if addend is None:
                torch.mm(rows[start:stop], dense, out = out[start:stop])
            else:
                torch.addmm(addend[start:stop], rows[start:stop], dense, out = out[start:stop])
        return out

    @staticmethod
    def backward(ctx, grad):
        to_addend = grad if ctx.needs_input_grad[3] else None
        if not ctx.needs_input_grad[0]:
            return None, None, None, to_addend
        out = grad.new_empty(grad.shape[0], _stack_shape(ctx.weight)[2])
        for expert, start, stop in _spans(ctx.counts):
            torch.mm(grad[start:stop], decode_expert(ctx.weight, expert, grad.dtype), out = out[start:stop])
        return out, None, None, to_addend


class _TrainedExperts(torch.autograd.Function):
    """rows @ factor[expert] for rows sorted by expert; factor is (experts, in, out)."""

    @staticmethod
    def forward(ctx, rows, factor, counts):
        ctx.save_for_backward(rows, factor)
        ctx.counts = counts
        out = rows.new_empty(rows.shape[0], factor.shape[2])
        for expert, start, stop in _spans(counts):
            torch.mm(rows[start:stop], factor[expert], out = out[start:stop])
        return out

    @staticmethod
    def backward(ctx, grad):
        rows, factor = ctx.saved_tensors
        to_rows = torch.empty_like(rows) if ctx.needs_input_grad[0] else None
        to_factor = torch.zeros_like(factor) if ctx.needs_input_grad[1] else None
        for expert, start, stop in _spans(ctx.counts):
            if to_rows is not None:
                torch.mm(grad[start:stop], factor[expert].t(), out = to_rows[start:stop])
            if to_factor is not None:
                to_factor[expert] = rows[start:stop].t() @ grad[start:stop]
        return to_rows, to_factor, None


def expert_linear(rows, weight, counts, lora = ()):
    """rows @ (weight[expert] + scaling * left[expert] @ right[expert]).T, rows sorted by expert. The base product
    starts from the LoRA term: added to the rounded product, a small LoRA is rounded away in bf16."""
    total = None
    for left, right, scaling in lora:
        x = _TrainedExperts.apply(rows.to(right.dtype), right.transpose(1, 2), counts)
        x = _TrainedExperts.apply(x, left.transpose(1, 2), counts) * scaling
        total = x if total is None else total + x
    if total is None:
        return _FrozenExperts.apply(rows, weight, counts, None)
    if os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1") == "0":
        return _FrozenExperts.apply(rows, weight, counts, None) + total.to(rows.dtype)
    return _FrozenExperts.apply(rows, weight, counts, total.to(rows.dtype))


def _stacked_forward(self, hidden_states, top_k_index, top_k_weights, *args, **kwargs):
    tokens, top_k = hidden_states.shape[0], top_k_index.shape[-1]
    experts, order = torch.sort(top_k_index.reshape(-1), stable = True)
    counts = torch.bincount(experts, minlength = _stack_shape(self.gate_up_proj)[0]).tolist()
    lora = self.__dict__.get("_unsloth_expert_lora") or {}
    rows = expert_linear(hidden_states[order // top_k], self.gate_up_proj, counts, lora.get("gate_up_proj", ()))
    apply_gate = getattr(self, "_apply_gate", None)
    if apply_gate is not None:
        rows = apply_gate(rows)
    else:
        gate, up = rows.chunk(2, dim = -1)
        rows = self.act_fn(gate) * up
    rows = expert_linear(rows, self.down_proj, counts, lora.get("down_proj", ()))
    rows = torch.empty_like(rows).index_copy_(0, order, rows)
    out = (rows.view(tokens, top_k, -1) * top_k_weights.reshape(tokens, top_k, 1)).sum(dim = 1)
    return out.to(hidden_states.dtype)


def _forward_16bit(self, hidden_states, top_k_index, top_k_weights):
    """Transformers' argument names: expert parallel takes no other forward."""
    return _stacked_forward(self, hidden_states, top_k_index, top_k_weights)


def _standard_layout(module):
    """[gate; up] in gate_up_proj (experts, 2 * inner, hidden), down_proj (experts, hidden, inner), no biases."""
    if not getattr(module, "has_gate", True) or getattr(module, "is_concatenated", True) is False:
        return False
    if any(getattr(module, flag, False) for flag in ("has_bias", "is_transposed", "has_post_expert_norm")):
        return False
    if not hasattr(module, "_apply_gate") and not callable(getattr(module, "act_fn", None)):
        return False
    up, down = _stack_shape(module.gate_up_proj), _stack_shape(module.down_proj)
    return up[1] % 2 == 0 and down == (up[0], up[2], up[1] // 2)


def _packed_class(cls, forward = _stacked_forward):
    """Keeps the original class name: modules are matched by class name."""
    name = "_unsloth_4bit_experts" if forward is _stacked_forward else "_unsloth_16bit_experts"
    if name not in cls.__dict__:
        setattr(cls, name, type(cls.__name__, (cls,), {
            "__module__": cls.__module__, "__qualname__": cls.__qualname__, "forward": forward,
        }))
    return cls.__dict__[name]


_ROUTER_RENAME = {r"\.mlp\.router\.linear\.": ".mlp.router."}


def _gpt_oss_experts_class(original):
    class GptOssExperts(torch.nn.Module):
        """One Linear per expert, as on GPU, so adapters are interchangeable."""

        _unsloth_per_expert = True

        def __init__(self, config):
            super().__init__()
            self.num_experts = config.num_local_experts
            self.hidden_size = config.hidden_size
            self.intermediate_size = config.intermediate_size
            self.alpha = getattr(config, "swiglu_alpha", None) or 1.702
            self.limit = getattr(config, "swiglu_limit", None) or 7.0
            wide, inner = config.hidden_size, config.intermediate_size
            self.gate_up_projs = torch.nn.ModuleList(torch.nn.Linear(wide, 2 * inner) for _ in range(self.num_experts))
            self.down_projs = torch.nn.ModuleList(torch.nn.Linear(inner, wide) for _ in range(self.num_experts))
            # transformers initialises these names on a GptOssExperts; dropped after the load.
            for name in ("gate_up_proj", "gate_up_proj_bias", "down_proj", "down_proj_bias"):
                self.register_buffer(name, torch.empty(0), persistent = False)

        def _apply_gate(self, gate_up):
            gate = gate_up[..., ::2].clamp(max = self.limit)
            up = gate_up[..., 1::2].clamp(min = -self.limit, max = self.limit)
            return (up + 1) * (gate * torch.sigmoid(gate * self.alpha))

        def forward(self, hidden_states, router_indices = None, routing_weights = None):
            shape = hidden_states.shape
            hidden_states = hidden_states.reshape(-1, self.hidden_size)
            tokens, top_k = router_indices.shape
            if routing_weights.shape[1] != top_k:  # transformers 4 passes one weight per expert
                routing_weights = routing_weights.gather(1, router_indices)
            by_expert = torch.sort(router_indices.reshape(-1), stable = True)
            counts = torch.bincount(by_expert.values, minlength = self.num_experts).tolist()
            out = torch.zeros_like(hidden_states)
            for expert, start, stop in _spans(counts):
                slot = by_expert.indices[start:stop]
                token = slot // top_k
                rows = self._apply_gate(self.gate_up_projs[expert](hidden_states[token]))
                rows = self.down_projs[expert](rows) * routing_weights.reshape(-1)[slot].unsqueeze(-1)
                out.index_add_(0, token, rows.to(out.dtype))
            return out.view(shape)

    GptOssExperts.__module__, GptOssExperts.__qualname__ = original.__module__, original.__qualname__
    GptOssExperts._unsloth_fused_class = original
    return GptOssExperts


class FusedExpertsSource:
    """The stack is (experts, inputs, outputs), so each Linear weight is transposed."""

    def __init__(self, parts):
        self.parts = parts

    def write_blocks(self, f, shape, dtype):
        for make in self.parts:
            value = make()
            value = (value.t() if value.dim() == 2 else value).to(dtype).contiguous()
            if tuple(value.shape) != tuple(shape[1:]):
                raise RuntimeError("Unsloth (CPU): expert shape changed during merge.")
            f.write(memoryview(value.view(torch.uint8).numpy()))
        return True


_PER_EXPERT_KEY = re.compile(r"(.+\.experts\.(?:gate_up_proj|down_proj))s\.(\d+)\.(weight|bias)")


def fuse_per_expert_entries(entries):
    """Fuses gpt-oss's per expert Linears into the stacks that transformers, vLLM and llama.cpp read."""
    groups, out = {}, []
    for entry in entries:
        match = _PER_EXPERT_KEY.fullmatch(entry[0])
        if match is None:
            out.append(entry)
            continue
        name = match[1] + ("_bias" if match[3] == "bias" else "")
        if name not in groups:
            groups[name] = {}
            out.append(name)
        groups[name][int(match[2])] = entry
    for i, name in enumerate(out):
        if not isinstance(name, str):
            continue
        group = groups[name]
        if sorted(group) != list(range(len(group))) or any(e[3:] != group[0][3:] for e in group.values()):
            raise RuntimeError(f"Unsloth (CPU): the experts of {name} differ in number or shape.")
        _, _, _, elements, shape = group[0]
        # A bf16 GGUF's staging keeps float32 only for the experts that need it.
        dtype = functools.reduce(torch.promote_types, (e[2] for e in group.values()))
        out[i] = (name, FusedExpertsSource([group[e][1] for e in range(len(group))]), dtype, elements * len(group),
                  (len(group), *shape[::-1]))
    return out


def per_expert_targets(model, requested):
    """LoRA target_modules of gpt-oss's per expert Linears, the same names as on GPU."""
    requested = {requested} if isinstance(requested, str) else set(requested or ())
    leaves = (["gate_up_projs"] if requested & {"gate_proj", "up_proj", "gate_up_proj"} else []) + \
        (["down_projs"] if "down_proj" in requested else [])
    experts = max((m.num_experts for m in model.modules() if getattr(type(m), "_unsloth_per_expert", False)),
                  default = 0) if leaves else 0
    return [f"{leaf}.{i}" for leaf in leaves for i in range(experts)]


@contextlib.contextmanager
def _gpt_oss_per_expert_modules(keys):
    if not any(".experts.down_projs." in key for key in keys):
        yield {}
        return
    from transformers.models.gpt_oss import modeling_gpt_oss as modeling
    original = modeling.GptOssExperts
    modeling.GptOssExperts = _gpt_oss_experts_class(original)
    try:
        # Unsloth's GPU router holds its weight in a Linear.
        yield dict(_ROUTER_RENAME) if any(".router.linear." in key for key in keys) else {}
    finally:
        modeling.GptOssExperts = original


def _new_stack(data, state, shape, parts = None):
    from bitsandbytes.nn import Params4bit
    param = torch.Tensor._make_subclass(Params4bit, data)
    param.requires_grad = False
    param.quant_state = state
    param.blocksize, param.quant_type, param.quant_storage = state.blocksize, state.quant_type, data.dtype
    param.compress_statistics = parts is not None or bool(getattr(state, "nested", False))
    param.bnb_quantized = True
    param.module = None
    param._original_shape = torch.Size(shape)
    if parts is not None:
        param._unsloth_expert_states = parts
    return param


def _stack_converters(model_conversions, hf_quantizer, stacks):
    """transformers alone fuses the packed bytes as if they were weights and drops the scales."""
    from bitsandbytes.functional import QuantState
    from transformers.core_model_loading import ConversionOps, WeightConverter
    from transformers.quantizers.quantizers_utils import get_module_from_name

    def first(value):
        return value[0] if isinstance(value, list) else value

    class _Expert4bitDeserialize(ConversionOps):
        def __init__(self, sources, found, original, hf_quantizer):
            self.sources, self.found, self.original = sources, found, original
            self.hf_quantizer = hf_quantizer  # transformers >= 5.21 then keeps the stored dtypes

        def _dense(self, tensors, model, name, target_patterns, **kwargs):
            """Experts that this layer stores in 16-bit."""
            out = {s: tensors[f] for s, f in zip(self.sources, self.found) if f in tensors}
            for op in self.original.operations if self.original is not None else ():
                out = op.convert(out, source_patterns = self.sources, target_patterns = target_patterns,
                                 full_layer_name = name, model = model, **kwargs)
            if self.original is None:
                out = {target_patterns[0]: first(tensors[self.found[0]])}
            dtype = model.get_parameter(name).dtype
            return {k: first(v).to(dtype) if first(v).is_floating_point() else first(v) for k, v in out.items()}

        def convert(self, input_dict, model = None, full_layer_name = None, target_patterns = None, config = None,
                    missing_keys = None, **kwargs):
            tensors = dict(input_dict)
            if not any(s + suffix in tensors for s in self.sources for suffix in _AUX_SUFFIXES):
                return self._dense(tensors, model, full_layer_name, target_patterns, config = config,
                                   missing_keys = missing_keys)
            tensors = {k: v if isinstance(v, list) else [v] for k, v in tensors.items()}
            columns = [f for f in self.found if f in tensors]
            count = len(tensors[columns[0]]) if len(columns) == len(self.found) else 0
            states, shape = [], tuple(model.get_parameter(full_layer_name).shape)
            for i in range(count):
                row = []
                for source, found in zip(self.sources, self.found):
                    aux = {"weight" + s: tensors[source + s][i] for s in _AUX_SUFFIXES
                           if len(tensors.get(source + s, ())) == len(tensors[found])}
                    row.append(QuantState.from_dict(qs_dict = aux, device = torch.device("cpu")))
                states.append(row)
            get_module_from_name(model, full_layer_name)[0]._is_hf_initialized = True
            stacks.add(full_layer_name)
            if count == 1 and len(self.sources) == 1 and tuple(states[0][0].shape) == shape:
                return {target_patterns[0]: _new_stack(tensors[columns[0]][0], states[0][0], shape)}
            sizes = [tuple(s.shape) for s in states[0]] if states else []
            whole = states and all(len(s) == 2 and s[0] * s[1] % states[0][0].blocksize == 0 for s in sizes)
            if not whole or count != shape[0] or (sum(s[0] for s in sizes), sizes[0][1]) != shape[1:] \
                    or any([tuple(s.shape) for s in row] != sizes for row in states):
                raise ValueError(
                    f"Unsloth: the 4-bit experts of {full_layer_name} do not fit the model: the checkpoint has {count} "
                    f"of shape {sizes}, the model expects {shape}. Load with load_in_4bit = False.")
            data = torch.cat([tensors[f][i].reshape(-1) for i in range(count) for f in columns]).unsqueeze(-1)
            one = states[0][0]
            # No scales here: every expert keeps its own in _unsloth_expert_states.
            state = QuantState(absmax = torch.empty(0), shape = torch.Size(shape), code = one.code,
                               blocksize = one.blocksize, quant_type = one.quant_type, dtype = one.dtype)
            return {target_patterns[0]: _new_stack(data, state, shape, states)}

    def converter(sources, target, original):
        found = [s + "$" for s in sources]
        return WeightConverter(source_patterns = [s + suffix for s in sources for suffix in _AUX_SUFFIXES] + found,
                               target_patterns = target,
                               operations = [_Expert4bitDeserialize(sources, found, original, hf_quantizer)])

    twins = []
    for conversion in model_conversions:
        targets = getattr(conversion, "target_patterns", ())
        if isinstance(conversion, WeightConverter) and len(targets) == 1 and targets[0].endswith(_STACKS):
            twin = converter(list(conversion.source_patterns), targets[0], copy.deepcopy(conversion))
            twins.append((twin, conversion))
    # Repos that store the stack itself (experts.gate_up_proj and its state).
    for name in _STACKS:
        twin = converter([rf"experts.{name}"], f"experts.{name}", None)
        twins.append((twin, None))
    return twins


def _dense_outside_linears(op):
    """Only a Linear4bit can run a 4-bit weight; a router is no Linear in transformers 5, so it is decoded."""
    convert = op.convert

    def dense_convert(input_dict, model = None, full_layer_name = None, **kwargs):
        out = convert(input_dict, model = model, full_layer_name = full_layer_name, **kwargs)
        owner = model.get_submodule(full_layer_name.rpartition(".")[0])
        if isinstance(owner, torch.nn.Linear) or type(owner).__module__.startswith("bitsandbytes"):
            return out
        from bitsandbytes.functional import dequantize_4bit
        for name, value in out.items():
            if type(value).__name__ == "Params4bit" and getattr(value, "quant_state", None) is not None:
                value = dequantize_4bit(value.data, value.quant_state).reshape(value.quant_state.shape)
                out[name] = value.to(model.get_parameter(full_layer_name).dtype)
        return out

    op.convert = dense_convert


@contextlib.contextmanager
def _stacked_4bit_conversions(replaced):
    try:
        import transformers.conversion_mapping as conversion_mapping
        import transformers.modeling_utils as modeling_utils
        from transformers.core_model_loading import WeightConverter  # noqa: F401
    except ImportError:
        yield  # transformers 4 has one module per expert
        return
    original = conversion_mapping.get_model_conversion_mapping

    def get_model_conversion_mapping(model, key_mapping = None, hf_quantizer = None, *args, **kwargs):
        conversions = original(model, key_mapping, hf_quantizer, *args, **kwargs)
        if not getattr(hf_quantizer, "pre_quantized", False) or not any(
                hasattr(m, "gate_up_proj") and hasattr(m, "down_proj") for m in model.modules()):
            return conversions
        stacks = set()
        twins = _stack_converters(conversions, hf_quantizer, stacks)
        replaced[:] = twins
        for conversion in conversions:
            for op in getattr(conversion, "operations", None) or ():
                if type(op).__name__ == "Bnb4bitDeserialize":
                    _dense_outside_linears(op)
        # transformers >= 5.27 refuses a packed parameter of another shape unless the quantizer claims it.
        claims = hf_quantizer.param_needs_quantization
        hf_quantizer.param_needs_quantization = lambda model, name, **kw: name in stacks or claims(model, name, **kw)
        return [twin for twin, _ in twins] + list(conversions)

    holders = [h for h in (conversion_mapping, modeling_utils)
               if getattr(h, "get_model_conversion_mapping", None) is original]
    for holder in holders:
        holder.get_model_conversion_mapping = get_model_conversion_mapping
    try:
        yield
    finally:
        for holder in holders:
            holder.get_model_conversion_mapping = original


class load_4bit_experts:
    """Pass key_mapping to from_pretrained and call finish(model) after the load."""

    def __init__(self, keys):
        self._keys, self._replaced, self._stack = list(keys), [], contextlib.ExitStack()
        self.key_mapping = {}

    def __enter__(self):
        with contextlib.ExitStack() as stack:
            if any(".experts." in key for key in self._keys):
                self.key_mapping = stack.enter_context(_gpt_oss_per_expert_modules(self._keys))
                stack.enter_context(_stacked_4bit_conversions(self._replaced))
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *error):
        return self._stack.__exit__(*error)

    def finish(self, model, dtype = None):
        return finish_4bit_experts(model, self._replaced, dtype)


def finish_4bit_experts(model, replaced = (), dtype = None):
    """Call after the load; returns the number of experts modules that stay in 4-bit."""
    count = 0
    dtype = dtype or next((p.dtype for p in model.parameters() if p.is_floating_point() and p.dim() == 2
                           and type(p).__name__ != "Params4bit"), None)
    for name, module in model.named_modules():
        if getattr(type(module), "_unsloth_per_expert", False):
            for buffer in ("gate_up_proj", "gate_up_proj_bias", "down_proj", "down_proj_bias"):
                module._buffers.pop(buffer, None)
                module._non_persistent_buffers_set.discard(buffer)
            count += 1
            continue
        packed = [n for n, p in module._parameters.items() if is_4bit_stack(p)]
        if packed:
            if sorted(packed) != sorted(_STACKS) or not _standard_layout(module):
                raise ValueError(
                    f"Unsloth: {name} ({type(module).__name__}) stores {', '.join(packed)} in 4-bit, which the CPU "
                    "backend cannot run for this architecture. Load with load_in_4bit = False.")
            module.__class__ = _packed_class(type(module))
            count += 1
    conversions = getattr(model, "_weight_conversions", None)
    if replaced and conversions:
        own = {id(twin): original for twin, original in replaced}
        kept = [own.get(id(c), c) for c in conversions]
        model._weight_conversions = [c for i, c in enumerate(kept)
                                     if c is not None and not any(c is other for other in kept[:i])]
    if conversions:
        # A save reverses these conversions: drop the router rename and bitsandbytes' own, which has no reverse.
        ours = set(_ROUTER_RENAME)
        model._weight_conversions = [
            c for c in model._weight_conversions if not ours & set(getattr(c, "source_patterns", None) or ())
            and not any(type(op).__name__.startswith("Bnb") for op in getattr(c, "operations", None) or ())]
    if dtype == torch.bfloat16:
        # Decoding straight to bfloat16 is much faster than decoding to float16 or float32 and casting.
        for p in model.parameters():
            if type(p).__name__ == "Params4bit":
                for state in (getattr(p, "quant_state", None), *(s for row in getattr(p, "_unsloth_expert_states", ()) for s in row)):
                    if state is not None and state.dtype in (torch.float16, torch.float32):
                        state.dtype = dtype
    if count:
        for p in model.parameters():
            # transformers 5 keeps the stored dtypes: gpt-oss's repos hold embeddings, routers and biases in float16.
            if p.dtype in (torch.float16, torch.bfloat16) and p.dtype != dtype and type(p).__name__ != "Params4bit":
                p.data = p.data.to(dtype)
        _patch_param_wrapper()
    return count


def unpack_4bit_experts(model, dtype):
    """The per-expert Linears are already dense; only packed 4-bit stacks need decoding."""
    for name in [name for name, _ in model.named_modules()]:
        try:
            module = model.get_submodule(name)
        except AttributeError:
            continue  # a Linear of an experts module replaced below
        fused = getattr(type(module), "_unsloth_fused_class", None)
        if fused is not None:
            with torch.device("meta"):
                dense = fused(model.config.get_text_config())
            for stack in _STACKS:
                linears = getattr(module, stack + "s")
                weights = torch.empty(getattr(dense, stack).shape, dtype = dtype)
                bias = torch.empty(getattr(dense, stack + "_bias").shape, dtype = dtype)
                for expert, linear in enumerate(linears):
                    weights[expert], bias[expert] = linear.weight.detach().t(), linear.bias.detach()
                    linear.weight = linear.bias = None
                setattr(dense, stack, torch.nn.Parameter(weights))
                setattr(dense, stack + "_bias", torch.nn.Parameter(bias))
            model.set_submodule(name, dense.train(module.training))
            continue
        packed = [n for n, p in module._parameters.items() if is_4bit_stack(p)]
        for n in packed:
            weight = getattr(module, n)
            dense = torch.empty(tuple(weight._original_shape), dtype = dtype)
            for expert in range(dense.shape[0]):
                dense[expert] = decode_expert(weight, expert)
            setattr(module, n, torch.nn.Parameter(dense))
        if packed:
            module.__class__ = type(module).__mro__[1]


class _LogicalStack:
    """A 4-bit stack as PEFT reads it: the logical shape, everything else from the packed tensor."""

    def __init__(self, param):
        self._param = param
        self.shape = torch.Size(param._original_shape)
        self.ndim = len(self.shape)

    def dim(self):
        return self.ndim

    def __getattr__(self, name):
        return getattr(self._param, name)


def _takes_rows(experts):
    return getattr(type(experts), "forward", None) in (_stacked_forward, _forward_16bit)


def use_rows_for_16bit_experts(model):
    """PEFT adds the delta to a copy of the whole bf16 stack, which rounds a small LoRA away and also builds a dense
    gradient of the stack. The forward of the 4-bit experts takes the factors instead."""
    from peft.tuners.lora.layer import ParamWrapper
    experts = {id(b): b for b in (m.get_base_layer() for m in model.modules() if isinstance(m, ParamWrapper))}
    if sum(_use_rows_for_16bit(base) for base in experts.values()):
        _patch_param_wrapper()
    return model


def _use_rows_for_16bit(experts):
    if _takes_rows(experts):
        return True
    stacks = [getattr(experts, name, None) for name in _STACKS]
    if os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1") == "0" or not all(
        type(p) is torch.nn.Parameter and p.dim() == 3 and p.dtype == torch.bfloat16 and not p.requires_grad
        and p.device.type == "cpu" for p in stacks
    ):
        return False
    if "forward" in vars(experts) or not type(experts).__module__.startswith("transformers.models."):
        return False
    names = tuple(inspect.signature(type(experts).forward).parameters)
    if names != ("self", "hidden_states", "top_k_index", "top_k_weights") or not _standard_layout(experts):
        return False
    experts.__class__ = _packed_class(type(experts), _forward_16bit)
    return True


def _lora_factors(wrapper, adapter):
    """(left (experts, rows, rank), right (experts, rank, columns), scaling) of a ParamWrapper's adapter."""
    experts, rank = wrapper.num_experts, wrapper.r[adapter]
    a, b = wrapper.lora_A[adapter].weight, wrapper.lora_B[adapter].weight
    a = a.reshape(experts, rank, a.shape[1])
    b = b.reshape(b.shape[0], rank, experts).permute(2, 0, 1)
    if getattr(wrapper, "_did_swap_in_out_features", False):
        return b, a, wrapper.scaling[adapter]
    return a.transpose(1, 2), b.transpose(1, 2), wrapper.scaling[adapter]


def _patch_param_wrapper():
    """PEFT adds its delta to the whole parameter, which packed bytes cannot take."""
    from peft.tuners.lora.layer import ParamWrapper
    if getattr(ParamWrapper, "_unsloth_cpu_4bit_stacks", False):
        return
    get_param, activate, merge = ParamWrapper.get_param, ParamWrapper._activate_lora, ParamWrapper.merge

    def packed_get_param(self):
        param = get_param(self)
        return _LogicalStack(param) if is_4bit_stack(param) else param

    @contextlib.contextmanager
    def packed_activate(self, active_adapters):
        base = self.get_base_layer()
        if not is_4bit_stack(getattr(base, self.parameter_name, None)) and not (
            self.parameter_name in _STACKS and _takes_rows(base)
        ):
            with activate(self, active_adapters):
                yield
            return
        store = base.__dict__.setdefault("_unsloth_expert_lora", {})
        store[self.parameter_name] = [_lora_factors(self, a) for a in active_adapters or () if a in self.lora_A]
        try:
            yield
        finally:
            store.pop(self.parameter_name, None)

    def packed_merge(self, *args, **kwargs):
        if is_4bit_stack(getattr(self.get_base_layer(), self.parameter_name, None)):
            raise ValueError("Unsloth: LoRA cannot be merged into 4-bit experts in RAM on the CPU. "
                             "model.save_pretrained_merged(...) writes the merged model one expert at a time.")
        return merge(self, *args, **kwargs)

    ParamWrapper.get_param, ParamWrapper._activate_lora, ParamWrapper.merge = packed_get_param, packed_activate, packed_merge
    ParamWrapper._unsloth_cpu_4bit_stacks = True
