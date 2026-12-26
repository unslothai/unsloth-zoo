# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""vLLM adds a LoRA onto a layer output that is already rounded to bfloat16, and rounds again: an update under half a
step of the output is lost. Here vLLM's own kernel sums the two in float32 and rounds up or down by chance, so the update
arrives on average. The draw depends only on the two values and the column: the same tokens give the same output in every
batch. Same launch, same memory traffic, and tiles that fit the number of rows. No import of unsloth_zoo: vLLM's worker processes load this as a plugin."""

import importlib.util
import inspect
import linecache
import os
import sys
import textwrap

import torch

_OP = "vllm.lora.ops.triton_ops.lora_expand_op"
_LAYER = "vllm.lora.layers.base_linear"
_INHERITED = "UNSLOTH_VLLM_LORA_ADD"  # set by Unsloth: the vLLM processes it starts install the kernel as well
_VLLM_ADD = """\
        tiled_out = tl.load(c_ptr, mask=c_mask)
        tiled_c += tiled_out
"""
_ADD_BY_CHANCE = """\
        tiled_out = tl.load(c_ptr, mask=c_mask)
        if out_ptr.dtype.element_ty == tl.bfloat16 and cur_lora_ptr.dtype.element_ty == tl.bfloat16:
            u_out = tiled_out.to(tl.float32)
            u_term = tiled_c.to(tl.float32)
            # Both hold 16 bits: one word names the pair. The upper half of its product with an odd number, moved by the
            # column, is as even as random bits (it was compared with them) and takes two integer operations.
            u_x = u_out.to(tl.uint32, bitcast=True) | (u_term.to(tl.uint32, bitcast=True) >> 16)
            u_x = u_x.to(tl.int32) * -2048144777 + (offset_n[None, :] + 1) * -1640531527
            # 16 random bits below the bfloat16 mantissa, then truncated. A sum that bfloat16 holds has zeros there.
            u_sum = (u_out + u_term).to(tl.uint32, bitcast=True) + (u_x.to(tl.uint32) >> 16)
            tiled_c = (u_sum & 0xFFFF0000).to(tl.float32, bitcast=True).to(tl.bfloat16)
        else:
            tiled_c += tiled_out
"""
_VLLM_ADD_STREAMS = """\
        output.add_(lora_result)
"""
_state = {"kernel": None, "streams": False, "problem": "vLLM's LoRA kernels were not loaded", "launches": 0, "stream_launches": 0}


def wanted():
    """UNSLOTH_MERGE_ROUNDING=nearest, the switch of the merged rollouts and exports, gives vLLM's order back."""
    mode = os.environ.get("UNSLOTH_MERGE_ROUNDING", "auto").strip().lower()
    return mode in ("auto", "stochastic", "sr", "stochastic_rounding")


def installed():
    return _state["kernel"] is not None


def adds_on_two_streams():
    return bool(_state["streams"])


def _recompiled(kernel, changes, **names):
    """A Triton kernel built again from its source, with `changes` (old, new) in the text and other globals."""
    fn = kernel.fn
    source = inspect.getsource(fn)
    for old, new in changes:
        if source.count(old) != 1:
            raise NotImplementedError("this version writes the addition differently")
        source = source.replace(old, new)
    file = f"<unsloth {fn.__module__}.{fn.__name__}>"
    linecache.cache[file] = (len(source), None, source.splitlines(True), file)  # Triton reads the text back
    scope = dict(fn.__globals__, **names)
    exec(compile(source, file, "exec"), scope)
    return scope[fn.__name__]


def _run(kernel, grid, args, options):
    short = sys.modules.get("unsloth.kernels.triton_launch")
    if short is not None:  # Unsloth's launch: the same kernel, without Triton's work on the CPU for each call
        short.launch(kernel, grid, args, 0, {}, torch.cuda.current_device(), **options)
    else:
        kernel[grid](*args, **options)


def _tile(rows, slices, rank):
    """(rows, ranks, warps) of the tile that was fastest on an RTX 5060 Ti, or None for vLLM's: 64 rows by 32 ranks for
    any batch, also for one row. The result is the same bit for bit."""
    ranks = 16 if rank <= 32 else 32
    if slices == 1:
        return (16 if rows <= 64 else 32, ranks, 4)
    if rows > 64:
        return (64, 16, 2)
    if rows <= 16:
        return (16, ranks, 4)
    if rows <= 32 and rank <= 32:
        return (32, 16, 4)
    return (64, 16, 2) if rank <= 16 else None


class _Kernel:
    """vLLM's _lora_expand_kernel with the addition of this file; vLLM's own when switched off or after a failure."""

    def __init__(self, original, by_chance):
        self.original, self.by_chance = original, by_chance
        try:
            names = list(inspect.signature(by_chance.fn).parameters)
            self.at = [names.index(n) for n in ("out_ptr", "M", "N", "K", "BLOCK_M", "BLOCK_N", "BLOCK_K", "EVEN_K")]
        except Exception:
            self.at = None

    def _fit(self, grid, args, kwargs):
        """The launch with a tile for this many rows, where vLLM uses its default one."""
        if self.at is None or len(args) <= max(self.at):
            return grid, args, kwargs
        out, m, n, k, block_m, block_n, block_k, even_k = self.at
        rows, cols, rank = args[m], args[n], args[k]
        if (args[block_m], args[block_k], kwargs.get("num_warps")) != (64, 32, 4) or len(grid) != 3:
            return grid, args, kwargs
        if args[out].dtype is not torch.bfloat16 or getattr(torch.version, "hip", None):
            return grid, args, kwargs
        tile = _tile(rows, grid[1], rank)
        if tile is None or grid[0] != -(rows // -64) * -(cols // -args[block_n]):
            return grid, args, kwargs
        args = list(args)
        args[block_m], args[block_k], warps = tile
        args[even_k] = rank % args[block_k] == 0
        grid = (-(rows // -args[block_m]) * -(cols // -args[block_n]), *grid[1:])
        return grid, args, dict(kwargs, num_warps = warps)

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __getitem__(self, grid):
        if self.by_chance is None or not wanted():
            return self.original[grid]
        return lambda *args, **kwargs: self._launch(grid, args, kwargs)

    def _launch(self, grid, args, kwargs):
        try:
            fitted, values, options = self._fit(grid, args, kwargs)
            _run(self.by_chance, fitted, values, options)
            _state["launches"] += 1
        except Exception as error:
            if "out of memory" in str(error).lower():
                raise
            # A launch refuses before it writes, so vLLM's own kernel can still do the whole addition.
            self.by_chance = _state["kernel"] = None
            _state["problem"] = repr(error)
            say_not_installed()
            return self.original[grid](*args, **kwargs)


_BLOCK = 1024


def _streams_kernel():
    """out += term for bfloat16, summed and rounded as in _ADD_BY_CHANCE. Built on first use: it needs Triton."""
    global _streams_add
    if _streams_add is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _add_streams_kernel(out_ptr, term_ptr, N, out_stride, term_stride, BLOCK: tl.constexpr):
            row = tl.program_id(1).to(tl.int64)
            offset_n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offset_n < N
            out_at = out_ptr + row * out_stride + offset_n
            u_out = tl.load(out_at, mask = mask, other = 0.0).to(tl.float32)
            u_term = tl.load(term_ptr + row * term_stride + offset_n, mask = mask, other = 0.0).to(tl.float32)
            u_x = u_out.to(tl.uint32, bitcast = True) | (u_term.to(tl.uint32, bitcast = True) >> 16)
            u_x = u_x.to(tl.int32) * -2048144777 + (offset_n + 1) * -1640531527
            u_sum = (u_out + u_term).to(tl.uint32, bitcast = True) + (u_x.to(tl.uint32) >> 16)
            tl.store(out_at, (u_sum & 0xFFFF0000).to(tl.float32, bitcast = True).to(tl.bfloat16), mask = mask)

        _streams_add = _add_streams_kernel
    return _streams_add


_streams_add = None


def add_streams(output, term):
    """vLLM's `output.add_(lora_result)` where the layer and its LoRA run on two streams."""
    if (
        _state["streams"] and wanted() and output.dtype is torch.bfloat16 and term.dtype is torch.bfloat16 and output.dim() == 2
        and output.shape == term.shape and output.stride(1) == 1 == term.stride(1) and output.is_cuda
    ):
        try:
            rows, cols = output.shape
            grid = (-(cols // -_BLOCK), rows)
            args = (output, term, cols, output.stride(0), term.stride(0), _BLOCK)
            _run(_streams_kernel(), grid, args, {"num_warps": 4})
            _state["stream_launches"] += 1
            return
        except Exception as error:
            if "out of memory" in str(error).lower():
                raise
            _state["streams"], _state["problem"] = False, repr(error)
    output.add_(term)


def _install_streams(layer):
    """vLLM after 0.36 runs small batches, so nearly every step of an answer, on two streams."""
    owner = layer.BaseLinearLayerWithLoRA
    method = owner.__dict__.get("_apply_async_impl")
    if method is None or _state["streams"]:
        return
    source = textwrap.dedent(inspect.getsource(method))
    old = textwrap.dedent(_VLLM_ADD_STREAMS)
    if source.count("    " + old) != 1:
        return
    file = f"<unsloth {layer.__name__}._apply_async_impl>"
    source = source.replace("    " + old, "    _unsloth_add_streams(output, lora_result)\n")
    linecache.cache[file] = (len(source), None, source.splitlines(True), file)
    layer._unsloth_add_streams = add_streams
    scope = {}
    exec(compile(source, file, "exec"), layer.__dict__, scope)
    owner._apply_async_impl = scope["_apply_async_impl"]
    _state["streams"] = True


def _install(op):
    if isinstance(getattr(op, "_lora_expand_kernel", None), _Kernel):
        return
    try:
        expand = _recompiled(op.do_expand_kernel, [(_VLLM_ADD, _ADD_BY_CHANCE)])
        kernel = _recompiled(op._lora_expand_kernel, [], do_expand_kernel = expand)
        op._lora_expand_kernel = _state["kernel"] = _Kernel(op._lora_expand_kernel, kernel)
        _state["problem"] = None
    except Exception as error:
        _state["problem"] = repr(error)


_CHANGES = {_LAYER: _install_streams, _OP: _install}


def install():
    """In this process, and in the vLLM processes that it starts."""
    os.environ.setdefault(_INHERITED, "1")
    for name, change in _CHANGES.items():
        try:
            change(importlib.import_module(name))
        except Exception as error:
            _state["problem"] = repr(error)
    return installed()


def say_not_installed():
    """Once: this vLLM adds a LoRA in its own way."""
    if installed() or not wanted() or _state.get("said"):
        return
    _state["said"] = True
    print(
        "Unsloth: vLLM adds the LoRA in 16 bit here, so very small updates (the first steps of a training) are "
        f"partly lost in its answers. The exact addition could not be installed: {_state['problem']}"
    )


class _AfterImport:
    def __init__(self, name):
        self.name = name

    def find_spec(self, name, path = None, target = None):
        if name != self.name:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.loader is not None:
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _CHANGES[name](module)

            spec.loader.exec_module = exec_module
        return spec


def register():
    """vLLM calls this in each of its processes. Only those that Unsloth started, or a server with
    UNSLOTH_VLLM_LORA_ADD=1, are changed, and only once vLLM has imported its own kernel."""
    if os.environ.get(_INHERITED, "0").strip().lower() in ("", "0", "false", "off", "no"):
        return
    for name, change in _CHANGES.items():
        if name in sys.modules:
            change(sys.modules[name])
        else:
            sys.meta_path.insert(0, _AfterImport(name))
