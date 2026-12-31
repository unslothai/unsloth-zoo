# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "HAS_FLEX_ATTENTION",
    "FLEX_ATTENTION_BLOCK_SIZE",
    "_flex_attention",
    "flex_attention",
    "PREFILL_KERNEL_OPTIONS",
    "decode_kernel_options",
    "decode_kernel_kwargs",
    "create_block_mask_cached",
    "create_block_mask",
    "compiled_create_block_mask",
    "reused_compiled_create_block_mask",
    "clear_block_mask_cache",
    "FlexAttentionCache",

    "causal_mask",
    "generate_causal_mask_with_padding",
    "generate_decoding_causal_mask_with_padding",

    "generate_sliding_window_mask",
    "generate_sliding_window_mask_with_padding",
    "generate_decoding_sliding_window_mask_with_padding",

    "generate_causal_mask_with_valid_tokens",
    "generate_sliding_window_mask_with_valid_tokens",
]

import os
import weakref
import torch
import functools
from unsloth_zoo.temporary_patches.common import torch_compile, _torch_compile
FLEX_ATTENTION_KV_INCREMENT = 512
_TORCH_VERSION = tuple(int(x) for x in torch.__version__.split(".")[:2])
_LEGACY_CUDA_FLEX = torch.version.cuda is not None and (2, 6) <= _TORCH_VERSION < (2, 11)


def _single_column(mask):
    count = mask[..., 0].to(dtype = torch.int32, copy = True, memory_format = torch.contiguous_format)
    return count, torch.zeros_like(mask, dtype = torch.int32, memory_format = torch.contiguous_format)


def _patch_block_counts(flex):
    import inspect

    original = getattr(flex, "_dense_to_ordered", None)
    if getattr(original, "_unsloth_block_counts", False):
        return True
    try:
        if tuple(inspect.signature(original).parameters) != ("dense_mask",):
            return False
    except (TypeError, ValueError):
        return False

    @functools.wraps(original)
    def ordered(dense_mask):
        # Inductor can reduce two entries for a single tile, including the Q transpose.
        if torch.compiler.is_compiling() and dense_mask.is_cuda and dense_mask.shape[-1] == 1:
            return _single_column(dense_mask)
        return original(dense_mask)

    ordered._unsloth_block_counts = True
    flex._dense_to_ordered = ordered
    return True


try:
    from torch.nn.attention.flex_attention import _DEFAULT_SPARSE_BLOCK_SIZE as FLEX_ATTENTION_BLOCK_SIZE
    from torch.nn.attention.flex_attention import (
        flex_attention as _flex_attention,
        create_block_mask as _create_block_mask,
    )
    HAS_FLEX_ATTENTION = True
    from torch.nn.attention.flex_attention import _score_mod_signature, _mask_mod_signature

    # Read VRAM from device properties: mem_get_info pins a context at import.
    from unsloth_zoo.integrated_device import cuda_total_memory
    vram_of_gpu = min(
        cuda_total_memory(i, props = torch.cuda.get_device_properties(i))/1024/1024/1024
        for i in range(torch.cuda.device_count())
    )
    kernel_options = None
    if vram_of_gpu <= 16:
        kernel_options = {
            "BLOCK_M": 32,
            "BLOCK_N": 32,
            "BLOCK_M1": 32,
            "BLOCK_N1": 32,
            "BLOCK_M2": 32,
            "BLOCK_N2": 32,
        }
        _flex_attention = functools.partial(_flex_attention, kernel_options = kernel_options)
    elif vram_of_gpu <= 24:
        kernel_options = {
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "BLOCK_M1": 32,
            "BLOCK_N1": 64,
            "BLOCK_M2": 64,
            "BLOCK_N2": 32,
        }
        _flex_attention = functools.partial(_flex_attention, kernel_options = kernel_options)
    pass
    flex_attention = _torch_compile(_flex_attention)
    if flex_attention is not _flex_attention:
        from unsloth_zoo.rocm_flex_static import rocm_static_flex

        def _rocm_static_flex_entry(query, key, value, *args, **kwargs):
            return _flex_attention(query, key, value, *args, **kwargs)
        # ROCm: static compile when backward runs, as symbolic lengths gave NaN grads on gfx1151.
        flex_attention = rocm_static_flex(flex_attention, _rocm_static_flex_entry)
    # AUTO sends <128-row queries to flex_decoding, invalid if q_len*GQA>128 (CheckpointError).
    PREFILL_KERNEL_OPTIONS = {**(kernel_options or {}), "FORCE_USE_FLEX_ATTENTION": True}

    # torch >= 2.9: return_lse's deprecation warning is a graph break on 2.10; use AuxRequest.
    try:
        from torch.nn.attention.flex_attention import AuxRequest as _AuxRequest
        FLEX_LSE_KWARGS = {"return_aux": _AuxRequest(lse = True)}
    except Exception:
        FLEX_LSE_KWARGS = {"return_lse": True}

    def flex_output_and_lse(output):
        out, aux = output
        return out, (aux.lse if "return_aux" in FLEX_LSE_KWARGS else aux)

    @functools.lru_cache
    def create_block_mask_cached(mask_mod, M, N, device = "cuda"):
        return _create_block_mask(mask_mod, None, None, M, N, device = device)

    @functools.lru_cache
    def create_block_mask(mask_mod, bsz, head, M, N, device = "cuda"):
        return _create_block_mask(mask_mod, bsz, head, M, N, device = device)

    # Max bool elements of a dense mask built eagerly; above it, compile to keep memory O(blocks).
    _EAGER_BLOCK_MASK_MAX_ELEMENTS = 1 << 27

    _ONE_BLOCK_MISCOMPILE = _TORCH_VERSION < ((2, 11) if torch.version.cuda is not None else (2, 13))
    if _LEGACY_CUDA_FLEX:
        import torch.nn.attention.flex_attention as _flex_module
        _ONE_BLOCK_MISCOMPILE = not _patch_block_counts(_flex_module)

    def _compile_block_mask(bsz, head, M, N):
        blk = FLEX_ATTENTION_BLOCK_SIZE
        if not _ONE_BLOCK_MISCOMPILE or (M > blk and N > blk):
            return True
        padded = -(-M // blk) * blk * (-(-N // blk) * blk)
        return (bsz or 1) * (head or 1) * padded > _EAGER_BLOCK_MASK_MAX_ELEMENTS

    @torch.compiler.disable
    def _eager_create_block_mask(mask_mod, bsz, head, M, N, device):
        return _create_block_mask(mask_mod, bsz, head, M, N, device = device, _compile = False)

    def _build_block_mask(mask_mod, bsz, head, M, N, device):
        if not _compile_block_mask(bsz, head, M, N):
            return _eager_create_block_mask(mask_mod, bsz, head, M, N, device)
        return _create_block_mask(
            mask_mod, bsz, head, M, N, device = device, _compile = not torch.compiler.is_compiling(),
        )

    def compiled_create_block_mask_cached(mask_mod, M, N, device = "cuda"):
        return _build_block_mask(mask_mod, None, None, M, N, device)

    def compiled_create_block_mask(mask_mod, bsz, head, M, N, device = "cuda"):
        return _build_block_mask(mask_mod, bsz, head, M, N, device)

    # Shared across layers: mask_mods must never close over per-batch tensors.
    _BLOCK_MASK_CACHE = {}
    _BLOCK_MASK_CACHE_SIZE = 32

    # Masks a CUDA graph capture read must not be evicted: replay reads their buffers.
    _CAPTURED_BLOCK_MASKS = {}
    # Masks built in a graph capture are written only on replay: share only within that capture and stream.
    _CAPTURE_BUILT_BLOCK_MASKS = weakref.WeakKeyDictionary()
    _capturing_graph = getattr(getattr(torch.cuda, "CUDAGraph", None), "get_currently_capturing_graph", None)

    def _capture_built_masks(dev):
        if _capturing_graph is None:
            return None
        try:
            with torch.cuda.device(dev):
                graph = _capturing_graph()
            stream = torch.cuda.current_stream(dev)
            built = _CAPTURE_BUILT_BLOCK_MASKS.get(graph)
            if built is None:
                graph_ref = weakref.ref(graph)

                def release():   # must not hold the graph itself
                    g = graph_ref()
                    if g is not None:
                        _CAPTURE_BUILT_BLOCK_MASKS.pop(g, None)

                graph.register_destroy_callback(release)
                built = _CAPTURE_BUILT_BLOCK_MASKS[graph] = {}
            return built.setdefault(stream, {})
        except Exception:
            return None

    # None users: the graph can't be named, so the key stays pinned until clear_block_mask_cache.
    _CAPTURED_BLOCK_MASK_USERS = {}
    _CAPTURE_PINNED_KEYS = weakref.WeakKeyDictionary()

    def _unpin_captured(keys):
        for key in keys:
            users = _CAPTURED_BLOCK_MASK_USERS.get(key)
            if users is None:
                continue
            if users > 1:
                _CAPTURED_BLOCK_MASK_USERS[key] = users - 1
            else:
                _CAPTURED_BLOCK_MASK_USERS.pop(key, None)
                _CAPTURED_BLOCK_MASKS.pop(key, None)

    def _pin_captured(key, block_mask, dev):
        block_mask = _CAPTURED_BLOCK_MASKS.setdefault(key, block_mask)
        keys = None
        if _capturing_graph is not None:
            try:
                with torch.cuda.device(dev):
                    graph = _capturing_graph()
                keys = _CAPTURE_PINNED_KEYS.get(graph)
                if keys is None:
                    graph_ref = weakref.ref(graph)
                    keys = set()

                    def release(keys = keys):   # must not hold the graph itself
                        g = graph_ref()
                        if g is not None and _CAPTURE_PINNED_KEYS.get(g) is keys:
                            del _CAPTURE_PINNED_KEYS[g]
                        _unpin_captured(keys)
                        keys.clear()

                    # Unpinning can free buffers an in-flight replay reads, so sync its streams first.
                    graph.register_destroy_callback(release, synchronize_before_release = True)
                    _CAPTURE_PINNED_KEYS[graph] = keys
            except Exception:
                keys = None
        if keys is None:
            _CAPTURED_BLOCK_MASK_USERS[key] = None
        elif key not in keys:
            keys.add(key)
            users = _CAPTURED_BLOCK_MASK_USERS.get(key, 0)
            if users is not None:
                _CAPTURED_BLOCK_MASK_USERS[key] = users + 1
        return block_mask

    def clear_block_mask_cache(release_captured = False):
        """release_captured=True also frees graph capture masks: only once every such graph is gone."""
        _BLOCK_MASK_CACHE.clear()
        if release_captured:
            _CAPTURED_BLOCK_MASKS.clear()
            _CAPTURED_BLOCK_MASK_USERS.clear()
            _CAPTURE_PINNED_KEYS.clear()
            _CAPTURE_BUILT_BLOCK_MASKS.clear()

    _MULTI_GPU = torch.cuda.device_count() > 1

    def _capturing_on_other_device(dev):
        # is_current_stream_capturing only checks the current device, so switch to dev.
        if dev.index == torch.cuda.current_device():
            return False
        with torch.cuda.device(dev):
            return torch.cuda.is_current_stream_capturing()

    def _reused_block_mask(mask_mod, bsz, head, M, N, device):
        if os.environ.get("UNSLOTH_FLEX_MASK_REUSE", "1") == "0":
            _BLOCK_MASK_CACHE.clear()
            return compiled_create_block_mask(mask_mod, bsz, head, M, N, device = device)
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        capturing = dev.type == "cuda" and (
            torch.cuda.is_current_stream_capturing() or (_MULTI_GPU and _capturing_on_other_device(dev))
        )
        # Inference tensors cannot be saved for backward, so keep inference mode masks apart
        key = (mask_mod, bsz, head, M, N, dev, torch.is_inference_mode_enabled())
        block_mask = _BLOCK_MASK_CACHE.get(key)
        if block_mask is None:
            block_mask = _CAPTURED_BLOCK_MASKS.get(key)
            if block_mask is None and capturing:
                built = _capture_built_masks(dev)
                block_mask = None if built is None else built.get(key)
                if block_mask is None:
                    block_mask = compiled_create_block_mask(mask_mod, bsz, head, M, N, device = dev)
                    if built is not None:
                        built[key] = block_mask
                return block_mask
            # Masks grow ~quadratically, so only current-shape masks are kept.
            for k in [k for k in _BLOCK_MASK_CACHE if k[1:] != key[1:]]:
                del _BLOCK_MASK_CACHE[k]
            if len(_BLOCK_MASK_CACHE) >= _BLOCK_MASK_CACHE_SIZE:
                _BLOCK_MASK_CACHE.pop(next(iter(_BLOCK_MASK_CACHE)))
            if block_mask is None:
                block_mask = compiled_create_block_mask(mask_mod, bsz, head, M, N, device = dev)
            _BLOCK_MASK_CACHE[key] = block_mask
        if capturing:
            block_mask = _pin_captured(key, block_mask, dev)
        return block_mask

    # Run the lookup eagerly so compiled callers under CUDA graph capture still pin their mask.
    _reused_block_mask_eager = torch.compiler.disable(_reused_block_mask)

    def reused_compiled_create_block_mask(mask_mod, bsz, head, M, N, device = "cuda"):
        """UNSLOTH_FLEX_MASK_REUSE=0 disables reuse."""
        # Even with reuse off: the builder cannot be traced under fullgraph.
        if torch.compiler.is_compiling():
            return _reused_block_mask_eager(mask_mod, bsz, head, M, N, device)
        return _reused_block_mask(mask_mod, bsz, head, M, N, device)

    def causal_mask(batch_idx, head_idx, q_idx, kv_idx):
        """Causal mask for Flex Attention"""
        return q_idx >= kv_idx

    def generate_causal_mask_with_padding(padding_start_idx = None):
        assert padding_start_idx is not None and type(padding_start_idx) is torch.Tensor
        assert padding_start_idx.dim() == 1
        assert padding_start_idx.shape[0] >= 1
        def causal_mask(batch_idx, head_idx, q_idx, kv_idx):
            """Causal mask for Flex Attention"""
            q_start =  q_idx >= padding_start_idx[batch_idx]
            k_start = kv_idx >= padding_start_idx[batch_idx]
            return q_start & k_start & (q_idx >= kv_idx)
        causal_mask.__name__ = causal_mask.__doc__ = f"causal_mask_with_left_padding"
        return causal_mask

    def generate_decoding_causal_mask_with_padding(padding_start_idx = None):
        """For decoding only: padded queries are not masked, only padded keys."""
        assert padding_start_idx is not None and type(padding_start_idx) is torch.Tensor
        assert padding_start_idx.dim() == 1
        assert padding_start_idx.shape[0] >= 1
        def causal_mask(batch_idx, head_idx, q_idx, kv_idx):
            """Causal mask for Flex Attention"""
            k_start = kv_idx >= padding_start_idx[batch_idx]
            return k_start & (q_idx >= kv_idx)
        causal_mask.__name__ = causal_mask.__doc__ = f"decoding_causal_mask_with_left_padding"
        return causal_mask

    @functools.lru_cache
    def generate_sliding_window_mask(window_size: int):
        def sliding_window(batch_idx, head_idx, q_idx, kv_idx):
            causal_mask = q_idx >= kv_idx
            """
            [NOTE] Official PyTorch uses <= window_size which is (window_size+1) tokens
            Ie if window_size = 3, HuggingFace does the below:
            X
            X X
            X X X
              X X X
                X X X
            Whilst official PyTorch does (ie attends to the last 3 and itself)
            X
            X X
            X X X
            X X X X
              X X X X
            """
            windowed_mask = q_idx - kv_idx < window_size
            # Strict <: official PyTorch's <= window_size attends one extra token.
            return causal_mask & windowed_mask
        sliding_window.__name__ = sliding_window.__doc__ = f"sliding_window_{window_size}"
        return sliding_window

    def generate_sliding_window_mask_with_padding(window_size: int, padding_start_idx = None):
        assert padding_start_idx is not None and type(padding_start_idx) is torch.Tensor
        assert padding_start_idx.dim() == 1
        assert padding_start_idx.shape[0] >= 1
        def sliding_window(batch_idx, head_idx, q_idx, kv_idx):
            causal_mask = q_idx >= kv_idx
            windowed_mask = q_idx - kv_idx < window_size
            q_padded =  q_idx >= padding_start_idx[batch_idx]
            k_padded = kv_idx >= padding_start_idx[batch_idx]
            return q_padded & k_padded & causal_mask & windowed_mask
        sliding_window.__name__ = sliding_window.__doc__ = f"sliding_window_with_left_padding_{window_size}"
        return sliding_window

    def _pad_valid_to_blocks(valid):
        # torch 2.5 reads block-rounded positions: pad with False. Always a new tensor, so backward can save it.
        return torch.nn.functional.pad(valid, (0, -valid.shape[1] % FLEX_ATTENTION_BLOCK_SIZE))

    def generate_causal_mask_with_valid_tokens(valid):
        """valid is a (bsz, seq) bool mask; padded queries attend to nothing and output 0."""
        assert type(valid) is torch.Tensor and valid.dim() == 2 and valid.dtype == torch.bool
        valid = _pad_valid_to_blocks(valid)
        def causal_mask(batch_idx, head_idx, q_idx, kv_idx):
            return valid[batch_idx, q_idx] & valid[batch_idx, kv_idx] & (q_idx >= kv_idx)
        causal_mask.__name__ = causal_mask.__doc__ = "causal_mask_with_valid_tokens"
        return causal_mask

    def generate_sliding_window_mask_with_valid_tokens(window_size: int, valid):
        assert type(valid) is torch.Tensor and valid.dim() == 2 and valid.dtype == torch.bool
        valid = _pad_valid_to_blocks(valid)
        def sliding_window(batch_idx, head_idx, q_idx, kv_idx):
            keep = valid[batch_idx, q_idx] & valid[batch_idx, kv_idx]
            return keep & (q_idx >= kv_idx) & (q_idx - kv_idx < window_size)
        # No window in name: formatting a symbolic window_size is a Dynamo error on torch 2.11-2.13.
        sliding_window.__name__ = sliding_window.__doc__ = "sliding_window_with_valid_tokens"
        return sliding_window

    def generate_causal_mask_with_documents(document):
        assert type(document) is torch.Tensor and document.dim() == 1
        document = torch.nn.functional.pad(document, (0, -document.shape[0] % FLEX_ATTENTION_BLOCK_SIZE), value = -1)
        def causal_mask(batch_idx, head_idx, q_idx, kv_idx):
            return (document[q_idx] == document[kv_idx]) & (q_idx >= kv_idx)
        causal_mask.__name__ = causal_mask.__doc__ = "causal_mask_with_documents"
        return causal_mask

    def generate_sliding_window_mask_with_documents(window_size: int, document):
        assert type(document) is torch.Tensor and document.dim() == 1
        document = torch.nn.functional.pad(document, (0, -document.shape[0] % FLEX_ATTENTION_BLOCK_SIZE), value = -1)
        def sliding_window(batch_idx, head_idx, q_idx, kv_idx):
            keep = (document[q_idx] == document[kv_idx]) & (q_idx >= kv_idx)
            return keep & (q_idx - kv_idx < window_size)
        # No window size in the name, as in the valid-tokens variant: formatting a symbolic one fails under Dynamo.
        sliding_window.__name__ = sliding_window.__doc__ = "sliding_window_with_documents"
        return sliding_window

    def generate_decoding_sliding_window_mask_with_padding(window_size: int, padding_start_idx = None):
        """Ignores padding_start_idx on purpose: with KV size = window, it could mask every key."""
        return generate_sliding_window_mask(window_size)

    def get_score_mod_w_offset(score_mod: _score_mod_signature, _offset: torch.tensor):
        def _score_mod(score, b, h, q, kv):
            return score_mod(score, b, h, q + _offset, kv)
        return _score_mod

    def get_mask_mod_w_offset(mask_mod: _mask_mod_signature, _offset: torch.tensor):
        def _mask_mod(b, h, q, kv):
            return mask_mod(b, h, q + _offset, kv)
        return _mask_mod

    class FlexAttentionCache:
        __slots__ = \
            "offset", "offset_tensor", "mask_mod_with_offset", "block_mask", "mask_mod", \
            "max_length", "block_size", "sliding_window", "block_mask_slice",

        def __init__(self, key, mask_mod, sliding_window):
            bsz, heads_KV, qlen_KV, dim = key.shape
            if sliding_window is None:
                """
                Normal causal mask:
                    k0 k1 k2 k3 k4
                q0   X
                q1   X  X
                q2   X  X  X
                q3   X  X  X  X
                q4   X  X  X  X  X
                During decoding:
                    k0 k1 k2 k3 k4
                q0
                q1
                q2
                q3
                q4   X  X  X  X  X
                But q_index = 0, so we need an offset = 4
                If no offset, we get:
                   k0 k1 k2 k3 k4
                q0
                q1
                q2
                q3
                q4  X
                Which is wrong. We need q_idx=0 + offset=4 = 0+4 = 4
                Note it's offset==index since it's indexed from 0 as seen in
                https://pytorch.org/blog/flexattention-for-inference/
                https://github.com/meta-pytorch/gpt-fast/blob/6ecad9b5b6b987d17ac4303965545873d0192086/generate.py#L91
                """
                div, mod = divmod(qlen_KV, FLEX_ATTENTION_KV_INCREMENT)
                n = FLEX_ATTENTION_KV_INCREMENT*div + (FLEX_ATTENTION_KV_INCREMENT if mod != 0 else 0)
                self.offset = qlen_KV - 2 # Minus two since we need the block mask to use the saved offset_tensor
                # Minus 2, not -1, since offset is pre-incremented.
                if self.offset <= -2:
                    self.offset = -1
                self.sliding_window = None
            else:
                """
                Sliding window of 2 + causal mask:
                    k0 k1 k2 k3 k4
                q0   X
                q1   X  X
                q2      X  X
                q3         X  X
                q4            X  X
                During decoding:
                    k0 k1 k2 k3 k4
                q0
                q1
                q2
                q3
                q4            X  X
                If we set cache_implementation = "static" which we assume, we don't use an offset
                since the K is a rolling matrix of the past window size.
                Ie if sliding_window = 2, K is shape (2, dim). So in actuality, we get:
                    -- -- -- k3 k4
                q0
                q1
                q2
                q3
                q4            X  X
                But since we use a rolling matrix, offset = sliding_window-1 always ie 2-1 = 1
                    -- -- -- k0 k1
                q0
                q1
                q2
                q3(0)
                q4(1)         X  X
                Note it's offset==index since it's indexed from 0 as seen in
                https://pytorch.org/blog/flexattention-for-inference/
                https://github.com/meta-pytorch/gpt-fast/blob/6ecad9b5b6b987d17ac4303965545873d0192086/generate.py#L91
                For sliding window, it's always sliding_window - 1
                since 128 means index 127
                """
                n = sliding_window
                self.offset = min(sliding_window, qlen_KV) - 2 # Minus 2 since block mask is indexing
                if self.offset <= -2:
                    self.offset = -1
                self.sliding_window = sliding_window - 1 # Minus 1 since token 128 means index 127
            self.offset_tensor = torch.tensor(self.offset, device = key.device, dtype = torch.int32)
            self.block_mask = compiled_create_block_mask(mask_mod, bsz, heads_KV, n, n, device = key.device)
            self.mask_mod = mask_mod
            self.max_length = n
            self.block_size = self.block_mask.BLOCK_SIZE[0]
            self.mask_mod_with_offset = get_mask_mod_w_offset(self.mask_mod, self.offset_tensor)
            self.block_mask_slice = None

        def __call__(self, key):
            bsz, heads_KV, qlen_KV, dim = key.shape
            # Increment first, since offset_tensor is the index.
            if (self.sliding_window is None) or (self.offset < self.sliding_window):
                self.offset += 1
                self.offset_tensor.add_(1)
            elif (self.sliding_window is not None):
                # Block mask is fixed once the max window is reached.
                return self.block_mask_slice
            if self.offset >= self.max_length:
                self.max_length += FLEX_ATTENTION_KV_INCREMENT
                self.block_mask = compiled_create_block_mask(self.mask_mod, bsz, heads_KV, self.max_length, self.max_length, device = key.device)
                self.block_size = self.block_mask.BLOCK_SIZE[0]
            block_offset = self.offset // self.block_size
            block_mask_slice = self.block_mask[:, :, block_offset]
            block_mask_slice.mask_mod = self.mask_mod_with_offset
            # Must set seq_lengths as in gpt-fast generate.py (line 80).
            block_mask_slice.seq_lengths = (1, qlen_KV)
            self.block_mask_slice = block_mask_slice
            return block_mask_slice
    pass

except:
    HAS_FLEX_ATTENTION = False
    FLEX_ATTENTION_BLOCK_SIZE = None
    flex_attention = None
    PREFILL_KERNEL_OPTIONS = None
    create_block_mask_cached = None
    causal_mask = None
    generate_sliding_window_mask = None
    FlexAttentionCache = None
    reused_compiled_create_block_mask = None
    clear_block_mask_cache = None
    FLEX_LSE_KWARGS = {"return_lse": True}
    flex_output_and_lse = None
    generate_causal_mask_with_valid_tokens = None
    generate_sliding_window_mask_with_valid_tokens = None
    generate_causal_mask_with_documents = None
    generate_sliding_window_mask_with_documents = None
pass


def _triton_block_ptr_removed():
    # Unwrap only Triton's @builtin: a shim made with functools.wraps also points __wrapped__ at the removed stub.
    try:
        import inspect
        import linecache
        import triton.language as _tl
        import triton.language.core as _core
    except Exception:
        return False
    fn = getattr(_tl, "make_block_ptr", None)
    if fn is None:
        return True
    core_file = os.path.abspath(getattr(_core, "__file__", "") or "")
    for _ in range(8):
        code = getattr(fn, "__code__", None)
        if code is None:
            return False
        if (code.co_name == "wrapper" and os.path.abspath(code.co_filename) == core_file
                and getattr(fn, "__wrapped__", None) is not None):
            fn = fn.__wrapped__
            continue
        try:
            # Not inspect.getsource(code): it first resolves the path of every imported module.
            lines = linecache.getlines(code.co_filename)[code.co_firstlineno - 1 :]
            return _raises_removed_error("".join(inspect.getblock(lines)))
        except Exception:
            return False
    return False


def _raises_removed_error(source):
    # Only a sole `raise NotImplementedError(` statement counts; a shim may mention the removal.
    import ast
    import textwrap
    tree = ast.parse(textwrap.dedent(source))
    fn = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    if len(body) != 1 or not isinstance(body[0], ast.Raise) or body[0].exc is None:
        return False
    return "have been removed" in ast.unparse(body[0].exc)


def _torch_template_uses_block_ptr(*candidates):
    # Reads the first installed candidate group's files, no import; None when unknown.
    import importlib.util
    try:
        spec = importlib.util.find_spec("torch")
        roots = list(spec.submodule_search_locations or []) if spec is not None else []
    except Exception:
        return None
    for root in roots:
        for group in candidates:
            paths = [os.path.join(root, *rel.split("/")) for rel in group]
            if not os.path.exists(paths[0]):
                continue
            uses = False
            for path in paths:
                try:
                    with open(path, encoding = "utf-8") as f:
                        if "make_block_ptr" in f.read():
                            uses = True
                except Exception:
                    return None
            return uses
    return None


def _flex_decode_template_uses_block_ptr():
    # torch 2.6 - 2.12's flex_decoding template builds block pointers; 2.13+ does not.
    return _torch_template_uses_block_ptr(
        ("_inductor/kernel/flex/templates/flex_decode.py.jinja",),
        ("_inductor/kernel/flex_decoding.py",),
    )


def _flex_main_template_uses_block_ptr():
    # Block pointers up to torch 2.8 (non-TMA), tensor descriptors from 2.9.
    return _torch_template_uses_block_ptr(
        (
            "_inductor/kernel/flex/templates/flex_attention.py.jinja",
            "_inductor/kernel/flex/templates/common.py.jinja",
            "_inductor/kernel/flex/templates/flex_backwards.py.jinja",
            "_inductor/kernel/flex/templates/utilities.py.jinja",
        ),
        ("_inductor/kernel/flex_attention.py",),
    )


def _kernel_options_position():
    try:
        import inspect
        from torch.nn.attention.flex_attention import flex_attention as _torch_flex_attention
        return list(inspect.signature(_torch_flex_attention).parameters).index("kernel_options")
    except Exception:
        return 8


def _main_kernel_options(requested, forced_options):
    """torch 2.9 has no BACKEND, and 2.10+ rejects BACKEND together with FORCE_USE_FLEX_ATTENTION."""
    if requested is None:
        return dict(forced_options)
    requested = dict(requested)
    backend = requested.get("BACKEND")
    if backend in ("AUTO", "TRITON"):
        del requested["BACKEND"]
        if backend == "TRITON":
            requested["FORCE_USE_FLEX_ATTENTION"] = True
    if "BACKEND" in requested:
        return requested
    return {"FORCE_USE_FLEX_ATTENTION": True, **requested}


def _main_kernel_for_short_queries(flex_attention_fn, forced_options):
    """No functools.wraps: copying __dict__ would hand Dynamo the original callable and skip these options."""
    forced_options = dict(forced_options)
    position = _kernel_options_position()
    def flex_attention(*args, **kwargs):
        if len(args) > position:
            if "kernel_options" in kwargs:
                return flex_attention_fn(*args, **kwargs)  # both given: flex_attention raises its own TypeError
            kwargs["kernel_options"] = args[position]
            args = args[:position] + args[position + 1:]
        kwargs["kernel_options"] = _main_kernel_options(kwargs.get("kernel_options"), forced_options)
        return flex_attention_fn(*args, **kwargs)
    # Copy only the ROCm static marker, so rocm_static_flex does not wrap this call site twice.
    if getattr(flex_attention_fn, "_unsloth_rocm_static", False):
        flex_attention._unsloth_rocm_static = True
    return flex_attention


def _flex_decoding_unavailable(block_ptr_removed, decode_uses_block_ptr, main_uses_block_ptr):
    # An unknown (None) template answer never turns the workaround on.
    return bool(block_ptr_removed) and decode_uses_block_ptr is True and main_uses_block_ptr is False


# Decided at import: if flex_decoding fails to compile, Dynamo skips flex_attention process-wide.
_TRITON_BLOCK_PTR_REMOVED = bool(HAS_FLEX_ATTENTION) and _triton_block_ptr_removed()
_DECODE_USES_BLOCK_PTR = _flex_decode_template_uses_block_ptr() if _TRITON_BLOCK_PTR_REMOVED else None
_MAIN_USES_BLOCK_PTR = _flex_main_template_uses_block_ptr() if _TRITON_BLOCK_PTR_REMOVED else None
FLEX_DECODING_UNAVAILABLE = _flex_decoding_unavailable(_TRITON_BLOCK_PTR_REMOVED, _DECODE_USES_BLOCK_PTR, _MAIN_USES_BLOCK_PTR)
if _TRITON_BLOCK_PTR_REMOVED and (_DECODE_USES_BLOCK_PTR is True or _MAIN_USES_BLOCK_PTR is True):
    import triton
    from unsloth_zoo.log import logger
    if FLEX_DECODING_UNAVAILABLE:
        logger.warning(
            f"Unsloth: Triton {triton.__version__} has no block pointers, which torch {torch.__version__}'s "
            "flex_decoding needs; short queries use the main flex kernel instead. Install the Triton your torch pins "
            "to get flex_decoding back."
        )
    elif _MAIN_USES_BLOCK_PTR is True:
        logger.warning(
            f"Unsloth: Triton {triton.__version__} has no block pointers, which torch {torch.__version__}'s flex "
            "attention kernels need, so flex attention cannot compile and runs eagerly with much more memory. "
            "Install the Triton your torch pins."
        )
    else:
        logger.warning(
            f"Unsloth: Triton {triton.__version__} has no block pointers, which torch {torch.__version__}'s "
            "flex_decoding needs, and its main flex kernel could not be checked, so flex attention may run eagerly "
            "with much more memory. Install the Triton your torch pins."
        )
def _guarded_exports(compiled_flex_attention, raw_flex_attention, forced_options):
    return (
        _main_kernel_for_short_queries(compiled_flex_attention, forced_options),
        _main_kernel_for_short_queries(raw_flex_attention, forced_options),
    )


if FLEX_DECODING_UNAVAILABLE and flex_attention is not None:
    flex_attention, _flex_attention = _guarded_exports(flex_attention, _flex_attention, PREFILL_KERNEL_OPTIONS)


def decode_kernel_options():
    """An empty dict means AUTO, which sends a one-token query to flex_decoding."""
    return dict(PREFILL_KERNEL_OPTIONS) if FLEX_DECODING_UNAVAILABLE else {}


def decode_kernel_kwargs():
    """No kernel_options by default, so the compiled flex_attention keeps its own tile options."""
    return {"kernel_options": dict(PREFILL_KERNEL_OPTIONS)} if FLEX_DECODING_UNAVAILABLE else {}
