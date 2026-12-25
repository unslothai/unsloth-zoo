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

__all__ = [
    "patch_vllm",
    "vllm_dynamic_quant_supported",
    "convert_vllm_to_huggingface",
    "get_vllm_state_dict",
    "assert_same_state_dict",
    "load_vllm",
    "create_batches",
    "delete_vllm",
    "save_lora",
    "load_lora",
    "vllm_rollout_scope",
    "generate_batches",
    "convert_lora_modules",
    "return_lora_modules",
    "get_lora_supported_ranks",
]

from typing import Optional, List, Tuple, Dict, Any
import importlib.machinery
import importlib.util
import re
from collections import OrderedDict
import numpy as np
from copy import deepcopy
import math
import gc
import os
import ast
import sys
import traceback
import warnings
import shutil
import torch
from torch import __version__ as torch_version
import json
import psutil
import copy
import functools
import contextlib
import itertools
import threading
import weakref
import inspect
import textwrap
import types
from functools import partial
from .utils import _get_dtype, get_quant_type, Version, _config_get
from . import rocm_gemm_tables
from ._gc_passes import collect_garbage
from .empty_model import *
from .vllm_qwen4_exp import (
    is_qwen4_exp_config,
    extract_qwen4_exp_layer,
    extract_qwen4_exp_model,
    install_qwen4_exp_shared_tensors,
    patch_vllm_qwen4_exp,
    check_qwen4_moe_speculative,
    qwen4_moe_vllm_engine_args,
    _QWEN4_MOE_TO_QWEN4_EXP_ARCH,
)
from .empty_model import (
    FP8_MOE_SHARED_BLOCK,
    _is_gemma4_config,
    _import_vllm_bnb_loader_module,
    _resolve_safetensors_index,
)
from .hf_utils import (
    dtype_from_config,
    add_dtype_kwargs,
    set_dtype_in_config,
)
from .patching_utils import patch_model_and_tokenizer
from .vllm_deepseek_v41 import (
    is_deepseek_v41_config,
    deepseek_v41_fast_inference_refusal,
    deepseek_v41_engine_args,
    get_deepseek_v41_vllm_state_dict,
    convert_deepseek_v41_vllm_to_huggingface,
)
from .vllm_inkling2 import (
    is_inkling2_config,
    inkling2_vllm_refusal,
    inkling2_engine_args,
    get_inkling2_vllm_state_dict,
    convert_inkling2_vllm_to_huggingface,
    remap_inkling2_lora_keys,
    inkling2_profile_split_scope,
)
from unsloth_zoo.temporary_patches.common import (
    get_torch_compile_options,
    UNSLOTH_ENABLE_LOGGING,
)
from .log import logger
from .private_staging import keep_mode
from .device_type import DEVICE_TYPE, is_hip, device_is_bf16_supported
global LORA_REQUEST_ID

# Must be absolute: FlashInfer symlinks trtllm-gen MoE headers under this base; a relative one breaks sm100 builds.
def _maybe_set_flashinfer_workspace_base():
    if os.environ.get("FLASHINFER_WORKSPACE_BASE"):
        return
    try:
        from .compiler import get_compile_folder, UNSLOTH_COMPILE_LOCATION
        compile_folder, _ = get_compile_folder(use_tempfile = False)
        os.environ["FLASHINFER_WORKSPACE_BASE"] = os.path.abspath(compile_folder)
    except Exception:
        os.environ["FLASHINFER_WORKSPACE_BASE"] = os.path.abspath(os.environ.get(
            "UNSLOTH_COMPILE_LOCATION", "unsloth_compiled_cache"
        ))
pass
_maybe_set_flashinfer_workspace_base()

import logging
class HideLoggingMessage(logging.Filter):
    def __init__(self, text): self.text = text
    def filter(self, x): return not (self.text in x.getMessage())
pass

def _return_nothing(*args, **kwargs): return None
def _return_self_tokenizer(self, *args, **kwargs): return self.tokenizer

def _current_device_index():
    """The caller's current device: a torchrun rank has set_device(LOCAL_RANK) by now, a single process is on 0."""
    try:
        module = torch.cuda if DEVICE_TYPE in ("cuda", "hip") else getattr(torch, DEVICE_TYPE)
        if module.is_available():
            index = module.current_device()
            # torch.cpu.current_device() is the string "cpu", not an index.
            if isinstance(index, int): return index
    except Exception:
        pass
    return 0
pass

def get_target_device(index = None):
    # None means the rank's current device under torchrun (external_launcher); otherwise 0, and vLLM's own executor uses whatever device is current.
    if index is None:
        index = _current_device_index() if _torchrun_launch_info() is not None else 0
    if DEVICE_TYPE == "hip":
        return torch.device("cuda", index)
    return torch.device(DEVICE_TYPE, index)

_TORCHRUN_ENV_KEYS = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")

def _torchrun_launch_info(environ = None):
    """(rank, local_rank, world_size) when a torchrun-style launcher started this process, else None.

    A single process with the five variables set by hand (the DeepSpeed-in-a-notebook recipe) keeps
    vLLM's own executor: only a multi-process world or torchrun itself (TORCHELASTIC_RUN_ID, also
    for --nproc-per-node 1, whose agent store hangs the private group) takes the external launcher."""
    environ = os.environ if environ is None else environ
    if not all(environ.get(key) for key in _TORCHRUN_ENV_KEYS):
        return None
    try:
        rank, local_rank, world_size = (
            int(environ["RANK"]), int(environ["LOCAL_RANK"]), int(environ["WORLD_SIZE"])
        )
    except ValueError:
        return None
    if world_size < 1 or not (0 <= rank < world_size) or local_rank < 0:
        return None
    if world_size == 1 and not environ.get("TORCHELASTIC_RUN_ID"):
        return None
    return rank, local_rank, world_size
pass

def _process_group_timeout():
    """HF's ddp_timeout default (1800 s). The group is created at model load, before TrainingArguments
    exist, and the Trainer reuses it: UNSLOTH_DDP_TIMEOUT (seconds) sets it instead."""
    try:
        seconds = int(os.environ.get("UNSLOTH_DDP_TIMEOUT", "1800"))
    except ValueError:
        seconds = 1800
    return max(seconds, 1)
pass

def _torchrun_group_backend(local_index):
    """"cpu:gloo,cuda:nccl" on a CUDA / ROCm rank (CPU tensors keep a backend), else None (torch's pick)."""
    import torch.distributed as dist
    if local_index is None or not dist.is_gloo_available() or not dist.is_nccl_available():
        return None
    return "cpu:gloo,cuda:nccl"
pass

def _vllm_split_group_requested():
    try:
        return int(os.environ.get("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0") or "0") != 0
    except ValueError:
        return False
pass

def _init_torchrun_process_group(launch_info):
    """Bind this rank to its card and create the job's env:// group if nothing has yet.

    Returns the device index the rank was bound to, or None off CUDA / ROCm."""
    import torch.distributed as dist
    from datetime import timedelta
    rank, local_rank, world_size = launch_info
    local_index = None
    if DEVICE_TYPE in ("cuda", "hip") and torch.cuda.is_available():
        count = torch.cuda.device_count()
        # A per-rank CUDA_VISIBLE_DEVICES leaves one card visible while LOCAL_RANK still counts ranks.
        local_index = local_rank if local_rank < count else local_rank % max(count, 1)
        torch.cuda.set_device(local_index)
    if not dist.is_initialized():
        # HF ddp_timeout is 1800 s; backend None registers nccl only on CUDA, so CPU collectives (rank gates, FSDP2 rank agreements) need gloo beside it.
        kwargs = dict(backend = _torchrun_group_backend(local_index))
        if local_index is not None and _vllm_split_group_requested():
            kwargs = dict(backend = "cpu:gloo,cuda:nccl", device_id = torch.device("cuda", local_index))
        dist.init_process_group(
            init_method = "env://", timeout = timedelta(seconds = _process_group_timeout()), **kwargs
        )
    elif dist.get_world_size() != world_size:
        logger.warning(
            f"Unsloth: torch.distributed world size {dist.get_world_size()} != WORLD_SIZE {world_size}; "
            "vLLM joins the initialized group."
        )
    return local_index
pass

def _group_takes_cpu_tensors(group = None):
    """True when `group` has a CPU backend. backend None on CUDA reports "undefined" but is nccl only."""
    import torch.distributed as dist
    try:
        config = str(dist.get_backend_config(group)).lower()
    except Exception:
        config = str(dist.get_backend(group)).lower()
    if ":" in config:
        return any(part.split(":", 1)[0].strip() == "cpu" for part in config.split(","))
    return config not in ("nccl", "xccl", "hccl", "undefined")
pass

# (default group, its gloo twin)
_CPU_REDUCE_GROUP = [None, None]

def _cpu_reduce_group(group = None):
    """Gloo twin of the default group, or None. new_group is collective: callers run on every rank."""
    import torch.distributed as dist
    if group is not None or not dist.is_gloo_available():
        return None
    from torch.distributed.distributed_c10d import _get_default_group
    default = _get_default_group()
    if _CPU_REDUCE_GROUP[0] is not default:
        _CPU_REDUCE_GROUP[:] = [default, dist.new_group(backend = "gloo")]
    return _CPU_REDUCE_GROUP[1]
pass

def _all_reduce_int(value, op, group = None):
    """One int reduced over `group` (default: the job's group) on a backend that takes it."""
    import torch.distributed as dist
    tensor = torch.tensor([int(value)], dtype = torch.int64)
    if not _group_takes_cpu_tensors(group):
        cpu_group = _cpu_reduce_group(group)
        if cpu_group is not None:
            group = cpu_group
        else:
            tensor = tensor.to(get_target_device())
    dist.all_reduce(tensor, op = op, group = group)
    return int(tensor.item())
pass

def torchrun_ranks_agree(local_ok):
    """True when every torchrun rank passes its own check, else False on every rank.

    A per-card gate (an old GPU, a missing feature) can keep vLLM on one rank and drop it
    on another; external_launcher then has one rank in vLLM's world-group creation while
    the other is already in the Trainer's collectives, and both wait out the group
    timeout. Outside torchrun this returns `local_ok` without touching torch.distributed."""
    launch_info = _torchrun_launch_info()
    if launch_info is None:
        return bool(local_ok)
    import torch.distributed as dist
    _init_torchrun_process_group(launch_info)
    return _all_reduce_int(1 if local_ok else 0, dist.ReduceOp.MIN) == 1
pass

def _all_gather_ints(values, group = None):
    """Every rank's list of ints over `group` (default: the job's group), on a backend that takes them."""
    import torch.distributed as dist
    tensor = torch.tensor([int(v) for v in values], dtype = torch.int64)
    if not _group_takes_cpu_tensors(group):
        cpu_group = _cpu_reduce_group(group)
        if cpu_group is not None:
            group = cpu_group
        else:
            tensor = tensor.to(get_target_device())
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
    dist.all_gather(gathered, tensor, group = group)
    return [[int(x) for x in row.tolist()] for row in gathered]
pass

def _vllm_tp_engine_min(launch_info, tp, advisory, explicit = ()):
    """Element-wise MIN of `advisory` ints over the ranks of this rank's external_launcher TP engine.

    vLLM's external_launcher runs one engine per rank and the tp ranks of one engine must
    schedule the same batches: max_num_seqs, max_num_batched_tokens, max_model_len and the
    CUDA graph sizes all feed the scheduler and the padded forward shapes. vLLM only reduces
    the profiled KV bytes (determine_available_memory), so a rank with less free VRAM would
    otherwise pick a smaller tuple than its peers. TP groups are consecutive world ranks,
    rank // tp, as in vLLM's initialize_model_parallel and the shared seed. `explicit` user
    values must already agree. One small all_gather on the job's group, every rank."""
    advisory = [int(v) for v in advisory]
    tp = int(tp or 1)
    if launch_info is None or tp <= 1:
        return advisory
    import torch.distributed as dist
    _init_torchrun_process_group(launch_info)
    world = dist.get_world_size()
    if world % tp != 0:
        # _setup_vllm_external_launcher raises the same error on every rank.
        return advisory
    explicit = [int(v) for v in explicit]
    rows = _all_gather_ints(advisory + explicit)
    start = (dist.get_rank() // tp) * tp
    rows = rows[start : start + tp]
    n = len(advisory)
    if any(row[n:] != explicit for row in rows):
        raise ValueError(
            f"Unsloth: the {tp} ranks {start}..{start + tp - 1} of one tensor parallel vLLM engine got different "
            f"max_seq_length / max_num_seqs / max_num_batched_tokens ({[row[n:] for row in rows]}); "
            "pass the same values on every rank."
        )
    return [min(row[i] for row in rows) for i in range(n)]
pass

# Times vLLM's external_launcher executor finished its cross-rank MIN of free memory.
_EXTERNAL_LAUNCHER_MEMORY_REDUCES = 0

def _count_external_launcher_memory_reduces():
    """Count ExecutorWithExternalLauncher.determine_available_memory returns (vLLM 0.11+).

    That MIN all_reduce is the one cross-rank collective in an external_launcher engine's
    start: a rank failing before it leaves its peers waiting there, so a lone retry meets
    them again, but a rank failing after it is alone, since its peers have finished. False
    when this vLLM has no such executor, which keeps load_vllm's retries as they were."""
    try:
        from vllm.v1.executor.uniproc_executor import ExecutorWithExternalLauncher
    except Exception:
        return False
    original = ExecutorWithExternalLauncher.__dict__.get("determine_available_memory")
    if original is None:
        return False
    if getattr(original, "_unsloth_counts_reduces", False):
        return True
    @functools.wraps(original)
    def determine_available_memory(self, *args, **kwargs):
        global _EXTERNAL_LAUNCHER_MEMORY_REDUCES
        result = original(self, *args, **kwargs)
        _EXTERNAL_LAUNCHER_MEMORY_REDUCES += 1
        return result
    determine_available_memory._unsloth_counts_reduces = True
    ExecutorWithExternalLauncher.determine_available_memory = determine_available_memory
    return True
pass

def _external_launcher_world_group():
    try:
        from vllm.distributed.parallel_state import get_world_group
        return get_world_group().cpu_group
    except Exception:
        return None
pass

def _external_launcher_attempt_agreed(failed, error = None):
    """After an engine attempt that got past vLLM's cross-rank memory check, every rank reports.

    All succeeded: returns. All failed: returns, and load_vllm then agrees on retry or raise
    (_external_launcher_retry_agreed). Some failed: raises on every rank, since the ranks that started their engine cannot redo it
    and a rank retrying alone would wait in that collective for the rest of the group timeout."""
    import torch.distributed as dist
    group = _external_launcher_world_group()
    world = dist.get_world_size(group)
    failed_ranks = _all_reduce_int(1 if failed else 0, dist.ReduceOp.SUM, group)
    if failed_ranks == 0 or failed_ranks == world:
        return
    message = (
        f"Unsloth: vLLM failed to start on {failed_ranks} of {world} torchrun ranks after vLLM's "
        "cross-rank memory check, so every rank stops here together: one rank retrying alone "
        "would wait for the others until the process group times out. Lower "
        "gpu_memory_utilization (or free the busier GPUs) and relaunch."
    )
    if error is not None:
        message += f"\nThis rank's error:\n{error}"
    raise RuntimeError(message)
pass

def _external_launcher_retry_agreed(retrying, error = None):
    """After every rank failed past vLLM's cross-rank memory check: each rank reports whether it is
    about to retry. All retry: returns. Some stop: the ranks that would retry raise too (the
    stopping ranks keep raising their own error), since a lone retry would wait in vLLM's memory
    check until the process group times out."""
    import torch.distributed as dist
    group = _external_launcher_world_group()
    world = dist.get_world_size(group)
    stopping = world - _all_reduce_int(1 if retrying else 0, dist.ReduceOp.SUM, group)
    if stopping == 0 or not retrying:
        return
    message = (
        f"Unsloth: vLLM failed to start on every torchrun rank, and {stopping} of {world} ranks "
        "cannot retry, so every rank stops here together: one rank retrying alone would wait for "
        "the others until the process group times out. Lower gpu_memory_utilization (or free the "
        "busier GPUs) and relaunch."
    )
    if error is not None:
        message += f"\nThis rank's error:\n{error}"
    raise RuntimeError(message)
pass

_VLLM_EXPERT_PARALLEL_KEYS = (
    "data_parallel_size", "enable_expert_parallel", "expert_placement_strategy", "all2all_backend",
)

def _vllm_expert_parallel_engine_args(launch_info, standby, other_engine, max_loras = 1):
    # All Unsloth Zoo code licensed under LGPLv3
    if launch_info is None or launch_info[2] < 2:
        raise NotImplementedError(
            "Unsloth: an expert parallel vLLM engine needs torchrun with at least 2 ranks (one engine per rank)."
        )
    if other_engine:
        raise NotImplementedError(
            "Unsloth: an expert parallel vLLM engine is only built as the synchronous LLM (not the async engine, "
            "LLMEngine or `vllm serve` arguments)."
        )
    if max_loras != 1:
        # Every rank loads the one adapter in the same order, so an idle rank's dummy batch maps to the same one.
        raise NotImplementedError(
            f"Unsloth: an expert parallel vLLM engine serves one LoRA adapter at a time (max_loras = 1), got "
            f"max_loras = {max_loras}."
        )
    if standby and os.environ.get("UNSLOTH_VLLM_EP_STANDBY", "1") == "0":
        # Standby frees only the KV cache (the weights are the trainer's), on every rank at the same GRPO step.
        raise NotImplementedError(
            "Unsloth: UNSLOTH_VLLM_EP_STANDBY = 0 turns standby off for an expert parallel vLLM engine; "
            "unset UNSLOTH_VLLM_STANDBY as well."
        )
    from vllm.engine.arg_utils import EngineArgs
    good_keys = inspect.signature(EngineArgs).parameters.keys()
    missing = [key for key in _VLLM_EXPERT_PARALLEL_KEYS if key not in good_keys]
    if missing:
        raise NotImplementedError(
            f"Unsloth: this vLLM ({vllm_version}) has no {missing} engine arguments, which an expert parallel "
            "vLLM engine needs. Upgrade vLLM, or set fast_inference = False."
        )
    return dict(
        data_parallel_size        = launch_info[2],
        tensor_parallel_size      = 1,
        enable_expert_parallel    = True,
        expert_placement_strategy = "linear",
        all2all_backend           = "allgather_reducescatter",
    )
pass

EP_DUMMY_BATCHES_KEEPING_LORA = [0, 0]  # [dummy batches kept, of them mapped to a resident adapter]

def _keep_loras_in_ep_dummy_batches(llm):
    """Idle engines still step (LLMEngine.has_unfinished_requests_dp) to serve peers' tokens, so keep the resident LoRA
    rather than vLLM's dummy-run warmup LoRAs, which are loaded and then all removed."""
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        worker = llm.llm_engine.model_executor.driver_worker.worker
        runner = worker.model_runner
    except AttributeError as error:
        raise NotImplementedError(
            f"Unsloth: cannot reach this vLLM's worker to keep LoRA adapters in expert parallel dummy batches ({error}); "
            "set fast_inference = False."
        )
    if getattr(runner, "lora_config", None) is None:
        return
    manager = getattr(getattr(runner, "lora_manager", None), "_adapter_manager", None)
    for owner, name in ((runner, "maybe_dummy_run_with_lora"), (runner, "maybe_select_dummy_loras"),
                        (runner, "_set_active_loras"), (runner, "_dummy_run"), (manager, "lora_index_to_id")):
        if getattr(owner, name, None) is None:
            raise NotImplementedError(
                f"Unsloth: this vLLM's LoRA runner has no {name}, which keeping LoRA adapters in expert parallel "
                "dummy batches needs; set fast_inference = False."
            )
    original = worker.execute_dummy_batch
    if getattr(original, "_unsloth_keeps_loras", False):
        return
    import numpy as np
    # The last real batch's adapter ids: every rank generates the same request, so peers' tokens use them too.
    state = {"dummy": False, "last": ()}
    set_active = runner._set_active_loras

    def record_set_active_loras(prompt_lora_mapping, *args, **kwargs):
        if not state["dummy"]:
            state["last"] = tuple(sorted({int(i) for i in prompt_lora_mapping if int(i) > 0}))
        return set_active(prompt_lora_mapping, *args, **kwargs)
    runner._set_active_loras = record_set_active_loras

    @contextlib.contextmanager
    def keep_loras(lora_config, num_scheduled_tokens, num_sampled_tokens = None, remove_lora = True,
                   num_active_loras = 0, mapping_type = None):
        resident = [i for i in manager.lora_index_to_id if i is not None]
        if len(resident) > 1 or len(state["last"]) > 1:
            raise RuntimeError(
                f"Unsloth: an expert parallel vLLM engine holds {len(resident)} LoRA adapters; its dummy batches "
                "can keep only one (max_loras = 1)."
            )
        resident = [i for i in resident if i in state["last"]]
        if not resident:
            kwargs = {} if mapping_type is None else {"mapping_type": mapping_type}
            with runner.maybe_select_dummy_loras(
                lora_config, num_scheduled_tokens, num_sampled_tokens = num_sampled_tokens,
                num_active_loras = 0, **kwargs,
            ):
                yield
            return
        scheduled = np.asarray(num_scheduled_tokens, dtype = np.int32)
        sampled = np.ones_like(scheduled) if num_sampled_tokens is None else np.asarray(num_sampled_tokens)
        prompt = np.full(len(scheduled), resident[0], dtype = np.int32)
        args = (tuple(np.repeat(prompt, sampled).tolist()), tuple(np.repeat(prompt, scheduled).tolist()), set())
        # An empty request set loads and evicts nothing; the mapping marks the resident slot active.
        runner._set_active_loras(*args, **({} if mapping_type is None else {"mapping_type": mapping_type}))
        EP_DUMMY_BATCHES_KEEPING_LORA[1] += 1
        yield

    @functools.wraps(original)
    def execute_dummy_batch(*args, **kwargs):
        if os.environ.get("UNSLOTH_EP_VLLM_KEEP_DUMMY_LORA", "1") == "0":
            return original(*args, **kwargs)
        runner.maybe_dummy_run_with_lora = keep_loras
        state["dummy"] = True
        try:
            result = original(*args, **kwargs)
        finally:
            state["dummy"] = False
            runner.__dict__.pop("maybe_dummy_run_with_lora", None)
        EP_DUMMY_BATCHES_KEEPING_LORA[0] += 1
        return result
    execute_dummy_batch._unsloth_keeps_loras = True
    worker.execute_dummy_batch = execute_dummy_batch

    def select_lora(lora_request):
        # No real batch runs on a rank with no prompts, so load and select the call's adapter here.
        if lora_request is not None:
            llm.llm_engine.add_lora(lora_request)
        state["last"] = () if lora_request is None else (int(lora_request.lora_int_id),)
    llm._unsloth_ep_select_lora = select_lora
pass

def _setup_vllm_external_launcher(engine_args, launch_info):
    """One vLLM engine per torchrun rank, inside the job's own process group.

    vLLM's default single-process executor starts a private world_size = 1 group on a
    fresh `tcp://ip:port`. torchrun exports TORCHELASTIC_USE_AGENT_STORE=True, which makes
    torch's tcp:// rendezvous a TCPStore *client* of an agent store that only exists on
    MASTER_PORT, so engine init blocks until the store timeout (torch
    distributed/rendezvous.py `_create_c10d_store`). Flipping that variable is not enough:
    vLLM's private group then becomes the default WORLD of size 1 and the Trainer's DDP
    silently runs with one process per group. So create the real torchrun group first
    (env://, what accelerate would create) and let vLLM join it with the
    `external_launcher` executor: each rank is an independent data-parallel engine on
    cuda:LOCAL_RANK (vLLM parallel_state.initialize_model_parallel: "ExternalDP ...
    every dp rank can generate independently"), as TRL's colocate mode does.

    Returns the device index vLLM must see as LOCAL_RANK, or None if unchanged.
    """
    import torch.distributed as dist
    rank, local_rank, world_size = launch_info
    local_index = _init_torchrun_process_group(launch_info)
    engine_args["distributed_executor_backend"] = "external_launcher"
    # vLLM needs a seed with external_launcher; offset per rank as TRL colocate does (seed =
    # process_index // tp), else GRPO prompt copies on several ranks sample identical completions.
    # The ranks of one tensor parallel engine share a seed: they must sample the same tokens.
    tp = int(engine_args.get("tensor_parallel_size", 1) or 1)
    if dist.get_world_size() % tp != 0:
        raise NotImplementedError(
            f"Unsloth: vLLM tensor_parallel_size = {tp} must divide the torchrun world size "
            f"({dist.get_world_size()})."
        )
    engine_args["seed"] = int(engine_args.get("seed") or 0) + dist.get_rank() // tp
    if local_index is not None and local_index == local_rank:
        local_index = None
    print(
        f"Unsloth: torchrun rank {dist.get_rank()}/{dist.get_world_size()}: vLLM engine on "
        f"{get_target_device()} with the external_launcher executor"
        + (f", tensor parallel over {tp} ranks." if tp > 1 else ".")
    )
    return local_index
pass


def _check_vllm_tensor_parallel(
    tensor_parallel_size, config, use_bitsandbytes = False, is_fp8 = False, fp8_mode = None,
    use_async = False, use_engine = False, return_args = False, expert_parallel = False,
    is_vision_model = False, launch_info = None,
):
    """Return tensor_parallel_size if the training model can alias its per-rank shards, else raise."""
    # All Unsloth Zoo code licensed under LGPLv3
    tp = int(tensor_parallel_size or 1)
    if tp < 1:
        raise ValueError(f"Unsloth: tensor_parallel_size must be >= 1, got {tensor_parallel_size}.")
    if tp == 1: return 1
    what = f"Unsloth: a tensor parallel vLLM engine (tensor_parallel_size = {tp})"
    quant = getattr(config, "quantization_config", None)
    if use_bitsandbytes or is_fp8 or fp8_mode is not None or quant:
        raise NotImplementedError(
            f"{what} shares 16-bit weights only: bitsandbytes 4-bit and FP8 shards are packed per rank, so the "
            "training model cannot alias them. Load in 16-bit (load_in_4bit = False, no load_in_fp8), or use "
            "tensor_parallel_size = 1."
        )
    if use_async or use_engine or return_args or expert_parallel:
        raise NotImplementedError(
            f"{what} runs only as the synchronous colocated LLM under torchrun (no async engine, LLMEngine, "
            "`vllm serve` args or expert parallel)."
        )
    if is_vision_model or hasattr(config, "vision_config"):
        raise NotImplementedError(f"{what} supports text models only.")
    if launch_info is None:
        raise NotImplementedError(
            f"{what} needs torchrun: every tensor parallel rank is a torchrun process "
            "(the external_launcher executor)."
        )
    world_size = launch_info[2]
    if world_size % tp != 0:
        raise NotImplementedError(f"{what} needs tp to divide the torchrun world size ({world_size}).")
    text = getattr(config, "text_config", config)
    heads = getattr(text, "num_attention_heads", None)
    kv_heads = getattr(text, "num_key_value_heads", None) or heads
    if heads is None or heads % tp != 0 or kv_heads % tp != 0:
        raise NotImplementedError(
            f"{what} needs num_attention_heads ({heads}) and num_key_value_heads ({kv_heads}) divisible by tp: "
            "vLLM replicates key / value heads when there are fewer than tp, which the training shards do not."
        )
    return tp
pass


def _vllm_tp_group():
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        from vllm.distributed.parallel_state import get_tp_group
        group = get_tp_group()
    except Exception:
        return None
    if group is None or int(getattr(group, "world_size", 1)) <= 1: return None
    return group
pass


def _tag_vllm_tp_view(view, dim, full_shape, group):
    # All Unsloth Zoo code licensed under LGPLv3
    view._unsloth_vllm_tp = (int(dim), tuple(int(x) for x in full_shape), int(group.world_size), list(group.ranks))
    return view
pass


def vllm_tp_layout(tensor):
    """(dim, full_shape, tp, ranks) of a tagged vLLM tensor parallel view, else None."""
    # All Unsloth Zoo code licensed under LGPLv3
    return getattr(tensor, "_unsloth_vllm_tp", None)
pass


def _vllm_tp_proj_split(proj):
    """tp split of a vLLM layer: "col" (output rows), "row" (input columns), "vocab", or None (whole on every rank)."""
    # All Unsloth Zoo code licensed under LGPLv3
    if int(getattr(proj, "tp_size", 1) or 1) <= 1: return None
    names = {cls.__name__ for cls in type(proj).__mro__}
    if "VocabParallelEmbedding" in names: return "vocab"
    if "RowParallelLinear" in names: return "row"
    if "ColumnParallelLinear" in names: return "col"
    raise NotImplementedError(
        f"Unsloth: cannot share {type(proj).__name__} of a tensor parallel vLLM engine with training."
    )
pass


def _gather_vllm_vocab_parallel(proj, tensor, group):
    # All Unsloth Zoo code licensed under LGPLv3
    if int(getattr(proj, "num_added_embeddings", 0) or 0) != 0:
        raise NotImplementedError(
            "Unsloth: a tensor parallel vLLM embedding with added vocabulary rows cannot be gathered for training."
        )
    tensor = tensor.contiguous()
    device_group = getattr(group, "device_group", None)
    # Not an inference tensor: zero_pad_embedding_rows writes in place.
    with torch.inference_mode(False):
        if device_group is not None:
            out = torch.empty((tensor.shape[0] * int(group.world_size),) + tuple(tensor.shape[1:]),
                              dtype = tensor.dtype, device = tensor.device)
            torch.distributed.all_gather_into_tensor(out, tensor, group = device_group)
            return out
        out = group.all_gather(tensor, dim = 0)
        return out.clone() if out.is_inference() else out
pass


def _vllm_vocab_head_view(proj, prefix, weight, group):
    """This rank's untied lm_head rows as a tagged Shard(0) view, or None to gather a whole copy."""
    # All Unsloth Zoo code licensed under LGPLv3
    if prefix != "lm_head" and not prefix.endswith(".lm_head"): return None
    if os.environ.get("UNSLOTH_TP_VOCAB_PARALLEL", "").strip().lower() not in ("1", "true", "yes", "on"): return None
    if getattr(proj, "bias", None) is not None: return None
    if int(getattr(proj, "num_added_embeddings", 0) or 0) != 0: return None
    tp = int(group.world_size)
    vocab = int(getattr(proj, "org_vocab_size", -1))
    if vocab <= 0 or int(getattr(proj, "num_embeddings_padded", -1)) != vocab: return None
    if vocab % tp != 0 or tuple(weight.shape) != (vocab // tp, weight.shape[1]): return None
    indices = getattr(proj, "shard_indices", None)
    start = getattr(indices, "org_vocab_start_index", None)
    if start is not None and int(start) != int(group.rank_in_group) * (vocab // tp): return None
    if os.environ.get("UNSLOTH_VLLM_TP_ALIAS", "1") == "0": weight = weight.clone()
    return _tag_vllm_tp_view(weight, 0, (vocab, weight.shape[1]), group)
pass


def _check_vllm_tp_state_dict_model(vllm_internals, config, is_vision_model):
    # All Unsloth Zoo code licensed under LGPLv3
    text_config = getattr(config, "text_config", config)
    model_type = getattr(text_config, "model_type", "")
    refuse = None
    if is_vision_model or hasattr(config, "vision_config"): refuse = "vision models"
    elif is_deepseek_v41_config(config) or is_qwen4_exp_config(config) or _is_gemma4_config(config):
        refuse = f"{model_type}"
    else:
        model = getattr(vllm_internals, "model", None)
        layers = getattr(model, "layers", None)
        packed = getattr(vllm_internals, "packed_modules_mapping", None) or {}
        if layers is None: refuse = "this model layout"
        elif packed.get("qkv_proj") == ["qkv_proj"]: refuse = "a model whose HF checkpoint fuses qkv_proj"
        else:
            for kk, layer in enumerate(layers):
                attn, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
                ok = (
                    attn is not None and getattr(attn, "qkv_proj", None) is not None
                    and getattr(attn, "o_proj", None) is not None and not _is_vllm_mla_attention(attn)
                    and mlp is not None and getattr(mlp, "gate_up_proj", None) is not None
                    and getattr(mlp, "down_proj", None) is not None
                )
                if not ok:
                    refuse = f"layer {kk} (not a dense self_attn.qkv_proj / mlp.gate_up_proj decoder layer)"
                    break
    if refuse is not None:
        raise NotImplementedError(
            f"Unsloth: a tensor parallel vLLM engine shares weights with training for dense text decoders only "
            f"(Llama / Qwen / Mistral style), not {refuse}. Use tensor_parallel_size = 1."
        )
pass


def _tp_group_equal_inputs(group, payload):
    """Gather every rank's payload; compare only the first 3 fields, since equal tensors pickle unequally.
    After a call found the ranks equal, the next one exchanges only a digest first (full gather on mismatch);
    the mode is set from gathered results only, so every rank takes the same branch."""
    # All Unsloth Zoo code licensed under LGPLv3
    import pickle
    import torch.distributed as dist
    # UNSLOTH_VLLM_TP_INPUT_DIGEST = 0 must be set on every rank.
    if getattr(group, "_unsloth_tp_digest_first", False) and \
            os.environ.get("UNSLOTH_VLLM_TP_INPUT_DIGEST", "1") != "0":
        import hashlib
        digests = [None] * group.world_size
        digest = hashlib.sha256(pickle.dumps(payload[:3])).digest()
        dist.all_gather_object(digests, digest, group = group.cpu_group)
        if all(x == digests[0] for x in digests[1:]):
            TP_GROUP_GENERATE_CALLS["digest_same"] += 1
            return None, True
    gathered = [None] * group.world_size
    dist.all_gather_object(gathered, payload, group = group.cpu_group)
    first = pickle.dumps(gathered[0][:3])
    same = all(pickle.dumps(x[:3]) == first for x in gathered[1:])
    try: group._unsloth_tp_digest_first = same
    except Exception: pass
    return gathered, same
pass


TP_GROUP_GENERATE_CALLS = {"concatenated": 0, "same": 0, "digest_same": 0, "rng_synced": 0, "diverged": 0}

def _sync_tp_sampling_rng(group):
    """Every tp rank samples from the group's first rank's RNG states, else the ranks pick different tokens."""
    # All Unsloth Zoo code licensed under LGPLv3
    if os.environ.get("UNSLOTH_VLLM_TP_SYNC_RNG", "1") == "0": return
    import random
    import numpy
    import torch.distributed as dist
    states = [(
        random.getstate(), numpy.random.get_state(), torch.get_rng_state(),
        torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )]
    dist.broadcast_object_list(states, src = group.ranks[0], group = group.cpu_group)
    py, np_state, cpu, cuda = states[0]
    random.setstate(py)
    numpy.random.set_state(np_state)
    torch.set_rng_state(cpu)
    if cuda is not None: torch.cuda.set_rng_state(cuda)
    TP_GROUP_GENERATE_CALLS["rng_synced"] += 1
pass


def _check_tp_outputs_agree(group, outputs):
    # All Unsloth Zoo code licensed under LGPLv3
    if os.environ.get("UNSLOTH_VLLM_TP_CHECK", "1") == "0": return
    import array
    import hashlib
    import torch.distributed as dist
    # Framed per request and per completion, else a regrouping or an empty request hashes the same.
    digest = hashlib.sha256()
    for output in outputs:
        completions = list(getattr(output, "outputs", ()))
        digest.update(len(completions).to_bytes(8, "little"))
        for completion in completions:
            tokens = getattr(completion, "token_ids", ())
            try: tokens = array.array("q", tokens).tobytes()
            except (TypeError, OverflowError): tokens = repr(list(tokens)).encode()
            digest.update(len(tokens).to_bytes(8, "little"))
            digest.update(tokens)
            digest.update(repr((getattr(completion, "index", None), getattr(completion, "finish_reason", None),
                                getattr(completion, "stop_reason", None))).encode())
    mine = torch.frombuffer(bytearray(digest.digest()), dtype = torch.uint8)
    gathered = [torch.empty_like(mine) for _ in range(group.world_size)]
    dist.all_gather(gathered, mine, group = group.cpu_group)
    if any(not torch.equal(x, mine) for x in gathered):
        TP_GROUP_GENERATE_CALLS["diverged"] += 1
        raise RuntimeError(
            "Unsloth: the ranks of a tensor parallel vLLM engine generated different tokens for the same requests; "
            "their sampling RNG states differ. Do not reseed the ranks separately between generate calls, or pass "
            "a seed in SamplingParams."
        )
pass

def _install_single_bos_generate(llm):
    """Drop one leading BOS string from text prompts so vLLM's own BOS leaves exactly one.

    vLLM tokenizes text with special tokens, so a chat template prompt that already starts with BOS (Llama 3,
    Gemma) gets two, while the trainer tokenizes it with add_special_tokens = False. UNSLOTH_VLLM_SINGLE_BOS = 0 opts out.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    # LLMEngine (use_engine = True) has add_request / step, no generate.
    original = getattr(llm, "generate", None)
    if original is None or getattr(original, "_unsloth_single_bos", False): return llm
    # AsyncLLM.generate (async generator taking prompt =): left as is.
    if inspect.iscoroutinefunction(original) or inspect.isasyncgenfunction(original): return llm
    from collections.abc import Sequence
    try:
        tokenizer = llm.get_tokenizer()
        bos = getattr(tokenizer, "bos_token", None)
        bos_id = getattr(tokenizer, "bos_token_id", None)
        if not isinstance(bos, str) or not bos or bos_id is None: return llm
        if tokenizer("a").input_ids[:1] != [bos_id]: return llm
    except Exception:
        return llm

    def _strip(prompt):
        if isinstance(prompt, str):
            return prompt[len(bos):] if prompt.startswith(bos) else prompt
        if isinstance(prompt, dict) and "prompt_token_ids" not in prompt and isinstance(prompt.get("prompt"), str) \
                and prompt["prompt"].startswith(bos):
            prompt = dict(prompt)
            prompt["prompt"] = prompt["prompt"][len(bos):]
        return prompt

    def _engine_adds_bos():
        # Multimodal processors (Gemma 4 IT, PaliGemma) default add_special_tokens off: their template carries BOS.
        try:
            renderer = getattr(llm, "renderer", None)
            if renderer is None: renderer = getattr(getattr(llm, "llm_engine", None), "renderer", None)
            add = getattr(getattr(renderer, "default_cmpl_tok_params", None), "add_special_tokens", True)
            return add if isinstance(add, bool) else True
        except Exception:
            return True

    def _text(prompt):
        if isinstance(prompt, dict): prompt = prompt.get("prompt")
        return prompt if isinstance(prompt, str) else None

    @functools.wraps(original)
    def generate(prompts = None, *args, **kwargs):
        # add_special_tokens = False means vLLM adds no BOS, so the prompt's own must stay.
        tok_kwargs = kwargs.get("tokenization_kwargs") or {}
        if prompts is None or os.environ.get("UNSLOTH_VLLM_SINGLE_BOS", "1") == "0" \
                or not tok_kwargs.get("add_special_tokens", _engine_adds_bos()):
            return original(prompts, *args, **kwargs)
        if isinstance(prompts, (str, dict)):
            before = [prompts]
            prompts = _strip(prompts)
            after = [prompts]
        elif isinstance(prompts, Sequence) and not isinstance(prompts, (str, bytes)) \
                and any(isinstance(x, (str, dict)) for x in prompts):
            before = list(prompts)
            prompts = after = [_strip(x) for x in before]
        else:
            return original(prompts, *args, **kwargs)
        outputs = original(prompts, *args, **kwargs)
        # RequestOutput.prompt: give the caller back its own text.
        if isinstance(outputs, list) and len(outputs) == len(before):
            for output, b, a in zip(outputs, before, after):
                b, a = _text(b), _text(a)
                if b is not None and b != a and getattr(output, "prompt", None) == a:
                    try: output.prompt = b
                    except Exception: pass
        return outputs

    generate._unsloth_single_bos = True
    llm.generate = generate
    return llm
pass


def _install_tp_group_generate(llm):
    """Make the tp ranks step on the same requests: one generate over the gathered prompts, sliced back per rank."""
    # All Unsloth Zoo code licensed under LGPLv3
    group = _vllm_tp_group()
    if group is None or getattr(llm.generate, "_unsloth_tp_group", False): return
    original = llm.generate

    @functools.wraps(original)
    def generate(prompts = None, sampling_params = None, *args, **kwargs):
        if os.environ.get("UNSLOTH_VLLM_TP_GATHER", "1") == "0":
            return original(prompts, sampling_params, *args, **kwargs)
        single = prompts is None or isinstance(prompts, (str, dict)) or (
            isinstance(prompts, (list, tuple)) and len(prompts) != 0 and isinstance(prompts[0], int)
        )
        local = [prompts] if single else list(prompts)
        local_params = list(sampling_params) if isinstance(sampling_params, (list, tuple)) else sampling_params
        lora = kwargs.get("lora_request")
        lora_ids = [getattr(x, "lora_int_id", None) for x in lora] if isinstance(lora, (list, tuple)) \
            else getattr(lora, "lora_int_id", None)
        payload = (local, local_params, lora_ids, lora if isinstance(lora, (list, tuple)) else None)
        gathered, same = _tp_group_equal_inputs(group, payload)
        _sync_tp_sampling_rng(group)
        if same:
            TP_GROUP_GENERATE_CALLS["same"] += 1
            outputs = original(prompts, sampling_params, *args, **kwargs)
            _check_tp_outputs_agree(group, outputs)
            return outputs
        TP_GROUP_GENERATE_CALLS["concatenated"] += 1
        import pickle
        if isinstance(lora, (list, tuple)):
            if not all(isinstance(x[3], (list, tuple)) for x in gathered):
                raise RuntimeError(
                    "Unsloth: the ranks of a tensor parallel vLLM engine must all pass per-prompt lora_request lists, "
                    "or all one adapter."
                )
            kwargs["lora_request"] = [r for x in gathered for r in x[3]]
        elif any(isinstance(x[3], (list, tuple)) or x[2] != gathered[0][2] for x in gathered):
            raise RuntimeError(
                "Unsloth: the ranks of a tensor parallel vLLM engine passed different LoRA adapters to one generate."
            )
        counts = [len(x[0]) for x in gathered]
        every = [p for x in gathered for p in x[0]]
        if isinstance(local_params, list):
            every_params = [p for x in gathered for p in x[1]]
        else:
            if any(pickle.dumps(x[1]) != pickle.dumps(local_params) for x in gathered):
                raise RuntimeError(
                    "Unsloth: the ranks of a tensor parallel vLLM engine passed different sampling_params to one "
                    "generate; pass one list entry per prompt instead."
                )
            every_params = local_params
        outputs = original(every, every_params, *args, **kwargs)
        _check_tp_outputs_agree(group, outputs)
        start = sum(counts[: group.rank_in_group])
        return list(outputs)[start : start + counts[group.rank_in_group]]

    generate._unsloth_tp_group = True
    llm.generate = generate
pass


@contextlib.contextmanager
def _scoped_environ(updates):
    """Set os.environ keys for the block and restore the previous values (or absence) after."""
    saved = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            os.environ[key] = value
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
pass

def _device_empty_cache():
    if DEVICE_TYPE == "npu":
        torch.npu.empty_cache()
    elif DEVICE_TYPE == "xpu":
        torch.xpu.empty_cache()
    else:
        torch.cuda.empty_cache()
pass

def get_mem_info():
    if DEVICE_TYPE == "xpu":
        try:
            free_memory, total_memory = torch.xpu.mem_get_info()
        except Exception:
            # Raises on some Intel GPUs (Arc B580, Lunar Lake)
            index = torch.xpu.current_device()
            total_memory = torch.xpu.get_device_properties(index).total_memory
            free_memory = total_memory - torch.xpu.memory_reserved(index)
    elif DEVICE_TYPE == "npu":
        free_memory, total_memory = torch.npu.mem_get_info()
    else:
        free_memory, total_memory = torch.cuda.mem_get_info()
    return free_memory, total_memory
pass

# Whichever bitsandbytes module is resolved below (when vLLM is installed); defined here because load_vllm reads it outside that branch.
_vllm_bnb = None
_vllm_bnb_source = None
_vllm_bnb_error = None


def _resolve_bnb_compute_dtype(kwargs):
    # vLLM >= 0.28 builds the plugin config with no kwargs for online quantization,
    # so fall back to the dtype the GPU computes in.
    dtype = os.environ.get("UNSLOTH_bnb_4bit_compute_dtype")
    if dtype is None:
        dtype = kwargs.get("bnb_4bit_compute_dtype")
    if dtype is None:
        dtype = "bfloat16" if device_is_bf16_supported() else "float16"
    return dtype


def _set_registered_quant_config(method, config_cls):
    # A plugin registers the CLASS OBJECT, so a module attribute swap alone
    # leaves vLLM ignoring UNSLOTH_bnb_4bit_compute_dtype. In-tree re-imports
    # the attribute per call and registers nothing, hence the `in registry`.
    try:
        from vllm.model_executor.layers.quantization import (
            _CUSTOMIZED_METHOD_TO_QUANT_CONFIG as registry,
        )
    except ImportError:
        return
    if method in registry: registry[method] = config_cls
pass

if importlib.util.find_spec("vllm") is not None:
    # vLLM 0.28 removed the side-effect bindings of try-guarded submodule imports, so each vllm.<...> name below raised NameError.
    import vllm
    try:
        from vllm import __version__ as vllm_version
    except ImportError:
        try:
            from vllm.version import __version__ as vllm_version
        except ImportError:
            vllm_version = "0.0.0"

    if not UNSLOTH_ENABLE_LOGGING:
        # Hide the 'only supports adding LoRA' warning: for multimodal models vLLM currently only supports LoRA on the language model.
        try:
            from vllm.worker.model_runner import logger as vllm_logger
            vllm_logger.addFilter(HideLoggingMessage("only supports adding LoRA"))
            del vllm_logger
        except:
            pass
        try:
            from vllm.v1.worker.lora_model_runner_mixin import logger as vllm_logger
            vllm_logger.addFilter(HideLoggingMessage("only supports adding LoRA"))
            del vllm_logger
        except:
            pass
    pass

    # Allow unsloth dynamic quants to work
    def is_layer_skipped_bnb(prefix: str, llm_int8_skip_modules):
        components = prefix.split('.')
        vllm_check = any(
            module_name in components
            for module_name in llm_int8_skip_modules
        )

        components = set(".".join(components[:i+1]) for i in range(len(components)))
        unsloth_check = len(set(llm_int8_skip_modules) & components) != 0

        return vllm_check or unsloth_check
    pass

    # vLLM dequantizes double-quant scalars on the fly, so dequantize_dq is a pass-through; see vllm/model_executor/model_loader/bitsandbytes_loader.py.
    def dequantize_dq(quant_states):
        return quant_states
    def _dequantize_dq(self, quant_states):
        return quant_states
    # Never hard import bnb here: a failure would break every fast_inference run, not just 4-bit.
    try:
        from .vllm_bnb import resolve as _resolve_vllm_bnb
        _vllm_bnb, _bnb_loader, _vllm_bnb_source = _resolve_vllm_bnb()
    except Exception as _e:
        _vllm_bnb, _bnb_loader, _vllm_bnb_source = None, None, None
        _vllm_bnb_error = f"{type(_e).__name__}: {_e}"
    def _patch_bnb_loader(_bnb_loader):
        try:
            if _bnb_loader is None:
                raise ImportError("no bitsandbytes model loader")
            if hasattr(_bnb_loader, "dequantize_dq"):
                _bnb_loader.dequantize_dq = dequantize_dq
            elif hasattr(_bnb_loader.BitsAndBytesModelLoader, "_dequantize_dq"):
                _bnb_loader.BitsAndBytesModelLoader._dequantize_dq = _dequantize_dq
            pass
        except:
            pass
    _patch_bnb_loader(_bnb_loader)

    # Patch apply_bnb_4bit
    def _make_apply_4bit_weight(_vllm_bnb):
        if _vllm_bnb is None:
            # No bnb to wrap: only 4-bit needs this patch, and load_vllm raises there with install instructions, so the rest of this module stays usable.
            def _apply_4bit_weight(self, layer, x, bias = None):
                raise RuntimeError("Unsloth: `pip install vllm-bnb-plugin==0.0.3` for load_in_4bit.")
        elif not hasattr(_vllm_bnb, "apply_bnb_4bit"):
            # Make the compute dtype dynamic instead of forcing torch.bfloat16
            def _apply_4bit_weight(
                self,
                layer: torch.nn.Module,
                x: torch.Tensor,
                bias: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                from bitsandbytes import matmul_4bit

                original_type = x.dtype
                original_shape = x.shape
                reshape_after_matmul = False
                if x.ndim > 2:
                    x = x.reshape(-1, x.size(-1))
                    reshape_after_matmul = True

                qweight = layer.weight
                quant_states = qweight.bnb_quant_state
                offsets = qweight.bnb_shard_offsets
                inference_dtype = quant_states[0].dtype
                bf_x = x.to(inference_dtype) # Originally used bfloat16

                out_dim_0 = x.shape[0]
                out_dim_1 = sum(
                    [quant_state[1].shape[0] for quant_state in quant_states.items()])
                out = torch.empty(out_dim_0,
                                  out_dim_1,
                                  dtype=inference_dtype,
                                  device=x.device)

                current_index = 0
                for i in range(len(quant_states)):
                    output_size = quant_states[i].shape[0]
                    # matmul_4bit's out kwarg is more efficient but infeasible until bitsandbytes bug TimDettmers/bitsandbytes issue 1235 is fixed.
                    out[:, current_index:current_index + output_size] = matmul_4bit(
                        bf_x, qweight[offsets[i]:offsets[i + 1]].t(), quant_states[i])

                    current_index += output_size

                out = out.to(original_type)

                if reshape_after_matmul:
                    out = out.view(*original_shape[:-1], out.size(-1))

                if bias is not None:
                    out += bias

                return out
        else:
            # Newer vLLM versions have _apply_bnb_4bit
            apply_bnb_4bit = _vllm_bnb.apply_bnb_4bit
            # With UNSLOTH_VLLM_NF4_KERNELS=0 the op is still installed and runs the plugin's loop.
            try:
                from .vllm_nf4 import apply_nf4 as _unsloth_apply_nf4
                apply_bnb_4bit = _unsloth_apply_nf4() or apply_bnb_4bit
            except Exception:
                pass
            def _apply_4bit_weight(
                self,
                layer: torch.nn.Module,
                x: torch.Tensor,
                bias: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                original_type = x.dtype
                original_shape = x.shape
                reshape_after_matmul = False
                if x.ndim > 2:
                    x = x.reshape(-1, x.size(-1))
                    reshape_after_matmul = True

                qweight = layer.weight
                quant_states = qweight.bnb_quant_state
                offsets = qweight.bnb_shard_offsets
                inference_dtype = quant_states[0].dtype
                bf_x = x.to(inference_dtype) # Originally used bfloat16

                out_dim_0 = x.shape[0]
                out_dim_1 = sum(
                    [quant_state[1].shape[0] for quant_state in quant_states.items()])
                out = torch.empty(out_dim_0,
                                  out_dim_1,
                                  dtype=inference_dtype,
                                  device=x.device)
                apply_bnb_4bit(bf_x, qweight, offsets, out)
                out = out.to(original_type)

                if reshape_after_matmul:
                    out = out.view(*original_shape[:-1], out.size(-1))

                if bias is not None:
                    out += bias

                return out
            pass
        pass
        return _apply_4bit_weight
    pass
    _apply_4bit_weight = _make_apply_4bit_weight(_vllm_bnb)

    def patch_vllm_bitsandbytes():
        # All Unsloth Zoo code licensed under LGPLv3
        if _vllm_bnb is None: return
        _vllm_bnb.is_layer_skipped_bnb = is_layer_skipped_bnb
        _vllm_bnb.BitsAndBytesLinearMethod._apply_4bit_weight = _apply_4bit_weight

        try:
            from vllm.config import logger as vllm_config_logger
        except:
            # vLLM config refactor: this import isn't backwards compatible.
            from vllm.config.model import logger as vllm_config_logger
        hidden = {getattr(f, "text", None) for f in vllm_config_logger.filters if isinstance(f, HideLoggingMessage)}
        for text in ("not supported", "is not tested", "is not fully optimized", "not set"):
            if text not in hidden:
                vllm_config_logger.addFilter(HideLoggingMessage(text))
        del vllm_config_logger
    pass

    def _make_bnb_config_class(_vllm_bnb):
        # `object` keeps the class definition legal with no bnb; it is never installed then.
        _BitsAndBytesConfigBase = (
            _vllm_bnb.BitsAndBytesConfig if _vllm_bnb is not None else object
        )

        class BitsAndBytesConfig(_BitsAndBytesConfigBase):
            # All Unsloth Zoo code licensed under LGPLv3
            def __init__(self, *args, **kwargs):
                kwargs["bnb_4bit_compute_dtype"] = _resolve_bnb_compute_dtype(kwargs)
                print(f"Unsloth: vLLM Bitsandbytes config using kwargs = {kwargs}")
                super().__init__(*args, **kwargs)
        return BitsAndBytesConfig
    pass
    BitsAndBytesConfig = _make_bnb_config_class(_vllm_bnb)

    def _ensure_vllm_bnb():
        """Install vllm-bnb-plugin at first 4-bit use and bind it as import would have (UNSLOTH_VLLM_BNB_AUTO_INSTALL=0 opts out)."""
        global _vllm_bnb, _bnb_loader, _vllm_bnb_source, _vllm_bnb_error, _apply_4bit_weight, BitsAndBytesConfig
        if _vllm_bnb is not None: return True
        from . import vllm_bnb as _vb
        # A plugin that is installed but failed to load is reported, not reinstalled.
        if _vllm_bnb_error is not None or importlib.util.find_spec("vllm_bnb_plugin") is not None: return False
        if os.environ.get("UNSLOTH_VLLM_BNB_AUTO_INSTALL", "1") == "0": return False
        print(f"Unsloth: vLLM {vllm_version} has no built-in bitsandbytes, so installing {_vb.PLUGIN_SPEC} for load_in_4bit.")
        ok, output = _vb.install_plugin()
        if not ok:
            _vllm_bnb_error = f"`{_vb.INSTALL_HINT}` failed: {output}"
            return False
        try:
            _vb.reset()
            _vllm_bnb, _bnb_loader, _vllm_bnb_source = _vb.resolve()
        except Exception as e:
            _vllm_bnb_error = f"{type(e).__name__}: {e}"
            return False
        if _vllm_bnb is None: return False
        _patch_bnb_loader(_bnb_loader)
        _apply_4bit_weight = _make_apply_4bit_weight(_vllm_bnb)
        BitsAndBytesConfig = _make_bnb_config_class(_vllm_bnb)
        patch_vllm_bitsandbytes()
        return True
    pass

    def patch_vllm_compute_dtype(dtype = torch.float16):
        # All Unsloth Zoo code licensed under LGPLv3
        # vLLM uses the config file's compute_dtype; override it dynamically.
        if _vllm_bnb is None: return None
        old_config = _vllm_bnb.BitsAndBytesConfig

        dtype = str(dtype)
        if dtype.startswith("torch."): dtype = dtype[len("torch."):]
        os.environ["UNSLOTH_bnb_4bit_compute_dtype"] = dtype

        _vllm_bnb.BitsAndBytesConfig = BitsAndBytesConfig
        _set_registered_quant_config("bitsandbytes", BitsAndBytesConfig)
        return old_config
    pass

    def unpatch_vllm_compute_dtype(old_config):
        # All Unsloth Zoo code licensed under LGPLv3
        if _vllm_bnb is None: return
        _vllm_bnb.BitsAndBytesConfig = old_config
        _set_registered_quant_config("bitsandbytes", old_config)
        # pop, not del: a finally can run after an exit that already restored.
        os.environ.pop("UNSLOTH_bnb_4bit_compute_dtype", None)
    pass

    def patch_vllm_lora_tokenizer():
        # All Unsloth Zoo code licensed under LGPLv3
        # vLLM >= 0.22 (PR #35024) removed this module; LoRA now reuses the base
        # tokenizer, so guard the import like the tokenizer_group ones below.
        try:
            import vllm.transformers_utils.tokenizer
            vllm.transformers_utils.tokenizer.get_lora_tokenizer = _return_nothing
            vllm.transformers_utils.tokenizer.get_lora_tokenizer_async = _return_nothing
        except ImportError:
            pass

        try:
            import vllm.transformers_utils.tokenizer_group.tokenizer_group
            vllm.transformers_utils.tokenizer_group.tokenizer_group.get_lora_tokenizer = _return_nothing
            vllm.transformers_utils.tokenizer_group.tokenizer_group.get_lora_tokenizer_async = _return_nothing
        except:
            pass
        try:
            # New vLLM: TokenizerGroup is a class
            import vllm.transformers_utils.tokenizer_group
            vllm.transformers_utils.tokenizer_group.TokenizerGroup.get_lora_tokenizer = _return_self_tokenizer
            vllm.transformers_utils.tokenizer_group.TokenizerGroup.get_lora_tokenizer_async = _return_self_tokenizer
        except:
            pass
    pass

    from .vllm_lora_request import LoRARequest as PatchedLoRARequest
    from .vllm_lora_worker_manager import (
        WorkerLoRAManager as PatchedWorkerLoRAManager,
        LRUCacheWorkerLoRAManager as PatchedLRUCacheWorkerLoRAManager,
    )
    def patch_vllm_lora_load_tensors():
        import vllm.lora.request
        vllm.lora.request.LoRARequest = PatchedLoRARequest
        import vllm.lora.worker_manager
        vllm.lora.worker_manager.LoRARequest = PatchedLoRARequest
        vllm.lora.worker_manager.WorkerLoRAManager = PatchedWorkerLoRAManager
        vllm.lora.worker_manager.LRUCacheWorkerLoRAManager = PatchedLRUCacheWorkerLoRAManager
        try:
            import vllm.v1.worker.lora_model_runner_mixin
            vllm.v1.worker.lora_model_runner_mixin.LRUCacheWorkerLoRAManager = PatchedLRUCacheWorkerLoRAManager
        except:
            pass
        if os.getenv("UNSLOTH_DO_NOT_PATCH_V0_LRU_LORA_MANAGER", "0") == "1":
            return
        try:
            import vllm.worker.model_runner
            vllm.worker.model_runner.LRUCacheWorkerLoRAManager = PatchedLRUCacheWorkerLoRAManager
        except:
            pass
    pass

    def set_inductor_config(config, runtime_shape):
        if isinstance(runtime_shape, int):
            # Per-batchsize triton kernel tuning can help
            config["max_autotune"] = False # Very slow so disable
            config["coordinate_descent_tuning"] = True
    pass

    def patch_vllm_set_inductor_config():
        try:
            import vllm.compilation.compiler_interface
            vllm.compilation.compiler_interface.set_inductor_config = set_inductor_config
        except:
            pass
        return
else:
    def patch_vllm_bitsandbytes():
        return
    pass

    def _ensure_vllm_bnb():
        return False
    pass

    def patch_vllm_compute_dtype():
        return
    pass

    def unpatch_vllm_compute_dtype(old_config):
        return
    pass

    def patch_vllm_lora_tokenizer():
        return
    pass

    def patch_vllm_lora_load_tensors():
        return
    pass

    def patch_vllm_set_inductor_config():
        return
    pass
pass


def _bitsandbytes_is_usable():
    # find_spec only proves the wheel is on disk; a bitsandbytes built against another torch still fails its import with AttributeError, so import it.
    if importlib.util.find_spec("bitsandbytes") is None:
        return False
    try:
        import bitsandbytes
    except Exception:
        return False
    return True
pass


if _bitsandbytes_is_usable():
    import bitsandbytes.functional
    from bitsandbytes.utils import pack_dict_to_tensor, unpack_tensor_to_dict

    # Force offsets to be in float32 and not bfloat16 / float16
    @classmethod
    def from_dict(cls, qs_dict: Dict[str, Any], device: torch.device) -> "QuantState":
        """Unpack state_dict components into a QuantState (strings, dtypes, ints).

        qs_dict: state_dict relevant keys, prefixes stripped. The
        `quant_state.bitsandbytes__[nf4/fp4]` item may hold minor non-tensor items.
        """

        qs_key = [k for k, v in qs_dict.items() if "quant_state" in k and isinstance(v, torch.Tensor)]
        if not len(qs_key) and "quant_type" not in qs_dict:
            raise ValueError("Expected packed or unpacked quant_state items, found neither")
        elif len(qs_key) != 1 or qs_key[0].split(".")[-1] not in cls.valid_qs_type_keys:
            raise ValueError(
                f"There should be exactly one `quant_state` item with ending from {cls.valid_qs_type_keys}.\nDetected {qs_key}.",
            )

        if len(qs_key) == 1:
            first_qs_key = qs_key[0]
            qs_dict.update(unpack_tensor_to_dict(qs_dict.pop(first_qs_key)))

        qs_dict = {k.split(".")[-1]: v for k, v in qs_dict.items()}  # strip prefixes
        assert set(qs_dict.keys()).issubset(cls.valid_qs_keys)

        if "nested_absmax" in qs_dict:
            # Must use float32 - vLLM fails! On `device`, not "cuda", so XPU and CPU loads work.
            offset = torch.tensor(qs_dict["nested_offset"], dtype = torch.float32, device = device)
            state2 = cls(
                absmax=qs_dict["nested_absmax"].to(device),
                blocksize=qs_dict["nested_blocksize"],
                code=qs_dict["nested_quant_map"].to(device),
                dtype=getattr(torch, qs_dict["nested_dtype"]),
            )
        else:
            offset, state2 = None, None

        quant_state = cls(
            quant_type=qs_dict["quant_type"],
            absmax=qs_dict["absmax"].to(device),
            blocksize=qs_dict["blocksize"],
            code=qs_dict["quant_map"].to(device),
            # dtype=getattr(torch, qs_dict["dtype"]),
            # Patch over the compute dtype for vLLM
            dtype=getattr(torch, os.environ.get("UNSLOTH_bnb_4bit_compute_dtype", qs_dict["dtype"])),
            shape=torch.Size(qs_dict["shape"]) if qs_dict["shape"] is not None else None,
            offset=offset,
            state2=state2,
        )
        return quant_state
    pass

    import bitsandbytes.nn.modules
    class Linear4bit(bitsandbytes.nn.modules.Linear4bit):
        # All Unsloth Zoo code licensed under LGPLv3
        def __init__(self, *args, **kwargs):
            compute_dtype = os.environ.get("UNSLOTH_bnb_4bit_compute_dtype", None)
            if compute_dtype is not None:
                compute_dtype = getattr(torch, compute_dtype)
                kwargs["compute_dtype"] = compute_dtype
            super().__init__(*args, **kwargs)
    pass

    def patch_bitsandbytes_quant_state():
        # All Unsloth Zoo code licensed under LGPLv3
        bitsandbytes.functional.QuantState.from_dict = from_dict
        bitsandbytes.nn.modules.Linear4bit = Linear4bit
    pass

    def patch_bitsandbytes_compute_dtype(dtype):
        # All Unsloth Zoo code licensed under LGPLv3
        dtype = str(dtype)
        if dtype.startswith("torch."): dtype = dtype[len("torch."):]
        os.environ["UNSLOTH_bnb_4bit_compute_dtype"] = dtype
        return
    pass

    def unpatch_bitsandbytes_compute_dtype():
        del os.environ["UNSLOTH_bnb_4bit_compute_dtype"]
        return
else:
    def patch_bitsandbytes_quant_state():
        return
    pass

    def patch_bitsandbytes_compute_dtype(dtype):
        return
    pass

    def unpatch_bitsandbytes_compute_dtype():
        return
    pass
pass

def patch_vllm_untiled_moe_experts():
    """Decline vLLM's TRT-LLM LoRA MoE path: its tiled (E, H/64, 2I, 64) layout cannot alias HF's; Triton's can."""
    try:
        from vllm.model_executor.layers.fused_moe.oracle import unquantized as _unquantized
    except Exception as e:
        logger.info(f"Unsloth: no unquantized MoE oracle to patch: {e}")
        return False
    if not hasattr(_unquantized, "_trtllm_bf16_lora_supported"):
        return False
    _unquantized._trtllm_bf16_lora_supported = lambda moe_config: False
    logger.info("Unsloth: Forcing an untiled MoE backend so expert weights stay shareable.")
    return True
pass


def _unsloth_compiled_forward_target(forward):
    """The module-level `X_forward` a compiled `X.forward` delegates to, or None."""
    try:
        func = inspect.unwrap(forward)
        if not str(getattr(func, "__module__", "")).startswith("unsloth_compiled_module"):
            return None
        tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    except (AttributeError, OSError, SyntaxError, TypeError, ValueError):
        return None
    node = tree.body[0] if len(tree.body) == 1 else None
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    body = [x for x in node.body if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant))]
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return None
    call = body[0].value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
        return None
    if not (call.args and isinstance(call.args[0], ast.Name) and call.args[0].id == "self"):
        return None
    target = getattr(func, "__globals__", {}).get(call.func.id)
    return target if callable(target) and target is not func else None
pass


def patch_vllm_transformers_attention_interface():
    """Let vLLM's source-based attention lookup follow a compiled forward to its delegated `X_forward`."""
    try:
        from vllm.model_executor.models.transformers.fusers import attention as _attention
    except Exception:
        return False
    original = getattr(_attention, "interface_call", None)
    if original is None:
        return False
    if getattr(original, "__unsloth_follows_compiled_forward__", False):
        return True

    @functools.cache
    def interface_call(forward):
        call = original(forward)
        if call is not None:
            return call
        target = _unsloth_compiled_forward_target(forward)
        return original(target) if target is not None else None

    interface_call.__unsloth_follows_compiled_forward__ = True
    interface_call.__unsloth_original__ = original
    _attention.interface_call = interface_call
    return True
pass


_VLLM_DECORATED_HF_CLASSES = []
_CLASS_DICT_SKIP = frozenset(("__dict__", "__weakref__", "__doc__"))


def _copy_function(func):
    if not isinstance(func, types.FunctionType):
        return func
    copy = types.FunctionType(func.__code__, func.__globals__, func.__name__, func.__defaults__, func.__closure__)
    copy.__kwdefaults__ = func.__kwdefaults__
    copy.__dict__.update(func.__dict__)
    copy.__qualname__ = func.__qualname__
    copy.__module__ = func.__module__
    return copy
pass


def _isolate_vllm_decorated_class(owner, cls, before, bases, wrapper_cls):
    """Move vLLM's in-place `support_torch_compile` edits of `cls` onto a private subclass, so `cls` stays trainable."""
    # An assigned `__new__` cannot be deleted again: CPython then hands the class's arguments on to
    # `object.__new__`, which rejects them. vLLM >= 0.35 `stub_base_model` sets one that builds the class
    # as usual outside its stub, so it stays on `cls`.
    mutated = {
        key: value for key, value in cls.__dict__.items()
        if key not in _CLASS_DICT_SKIP and (key not in before or before[key] is not value)
        and not (key == "__new__" and key not in before)
    }
    added_base = cls.__bases__ != bases
    if not mutated and not added_base:
        return None
    namespace = dict(mutated)
    namespace["__module__"] = cls.__module__
    namespace["__qualname__"] = cls.__qualname__
    # Private copy: vLLM swaps `forward.__code__` while it compiles.
    namespace["forward"] = _copy_function(namespace.get("forward", getattr(cls, "forward", None)))
    extra = tuple(base for base in cls.__bases__ if base not in bases)
    if wrapper_cls is not None and wrapper_cls in cls.__bases__ and wrapper_cls not in extra:
        extra = extra + (wrapper_cls,)
    private = type(cls)(cls.__name__, (cls,) + extra, namespace)
    moved = 0
    modules = owner.modules() if isinstance(owner, torch.nn.Module) else ()
    for module in modules:
        if type(module) is cls:
            module.__class__ = private
            moved += 1
    for key in mutated:
        if key in before:
            setattr(cls, key, before[key])
        else:
            delattr(cls, key)
    if added_base:
        cls.__bases__ = bases
    return private, moved
pass


def patch_vllm_transformers_backend_class_isolation():
    try:
        from vllm.model_executor.models.transformers import base as _base
    except Exception:
        return False
    Base = getattr(_base, "Base", None)
    original_decorator = getattr(_base, "support_torch_compile", None)
    if Base is None or original_decorator is None:
        return False
    if getattr(Base.__init__, "__unsloth_isolates_classes__", False):
        return True
    try:
        from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper as wrapper_cls
    except Exception:
        wrapper_cls = None

    def _recording(decorate):
        def apply(cls):
            if not isinstance(cls, type):
                return decorate(cls)
            before = dict(cls.__dict__)
            bases = cls.__bases__
            result = decorate(cls)
            _VLLM_DECORATED_HF_CLASSES.append((cls, before, bases))
            return result
        return apply

    @functools.wraps(original_decorator)
    def support_torch_compile(*args, **kwargs):
        if len(args) == 1 and not kwargs and isinstance(args[0], type):
            return _recording(original_decorator)(args[0])
        return _recording(original_decorator(*args, **kwargs))

    original_init = Base.__init__

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        mark = len(_VLLM_DECORATED_HF_CLASSES)
        try:
            original_init(self, *args, **kwargs)
        finally:
            records = _VLLM_DECORATED_HF_CLASSES[mark:]
            del _VLLM_DECORATED_HF_CLASSES[mark:]
            # Reverse order: a class decorated twice must end on its first snapshot.
            for cls, before, bases in reversed(records):
                _isolate_vllm_decorated_class(self, cls, before, bases, wrapper_cls)

    __init__.__unsloth_isolates_classes__ = True
    _base.support_torch_compile = support_torch_compile
    Base.__init__ = __init__
    return True
pass


def _is_unsloth_core_object(obj):
    obj = getattr(obj, "__func__", obj)
    try:
        obj = inspect.unwrap(obj)
    except Exception:
        pass
    module = getattr(obj, "__module__", None)
    return isinstance(module, str) and (module == "unsloth" or module.startswith("unsloth."))
pass


def _unsloth_patched_hf_names(module):
    patched = []
    for name, value in list(vars(module).items()):
        if isinstance(value, type) and value.__module__ == module.__name__:
            patched.extend(f"{name}.{attr}" for attr, item in list(vars(value).items()) if _is_unsloth_core_object(item))
        elif (isinstance(value, type) or callable(value)) and _is_unsloth_core_object(value):
            patched.append(name)
    return patched
pass


_PRISTINE_HF_MODELING_MODULES = {}


def _pristine_hf_modeling_module(module):
    """Re-executed unpatched copy of a transformers module, deliberately kept out of sys.modules."""
    name = module.__name__
    pristine = _PRISTINE_HF_MODELING_MODULES.get(name)
    if pristine is None:
        spec = getattr(module, "__spec__", None)
        if spec is None or spec.loader is None or not name.startswith("transformers.models."):
            return None
        pristine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pristine)
        _PRISTINE_HF_MODELING_MODULES[name] = pristine
    return pristine
pass


@contextlib.contextmanager
def _vllm_stock_hf_model_class(config):
    """Unpatched HF classes only while vLLM builds: Unsloth's fast forwards make vLLM refuse them."""
    registered = None
    try:
        from transformers import AutoModel
        mapping = AutoModel._model_mapping
        extra = getattr(mapping, "_extra_content", None)
        key = type(config)
        if isinstance(extra, dict) and key not in extra:
            model_cls = mapping[key]
            module = sys.modules.get(getattr(model_cls, "__module__", ""))
            patched = _unsloth_patched_hf_names(module) if module is not None else []
            if patched:
                pristine = _pristine_hf_modeling_module(module)
                stock_cls = getattr(pristine, model_cls.__name__, None) if pristine is not None else None
                if isinstance(stock_cls, type):
                    extra[key] = stock_cls
                    registered = (extra, key)
                    logger.info(
                        f"Unsloth: vLLM builds {model_cls.__name__} from unpatched transformers classes "
                        f"(Unsloth patched {', '.join(patched[:6])}{' ...' if len(patched) > 6 else ''})."
                    )
    except Exception as e:
        logger.info(f"Unsloth: could not give vLLM unpatched transformers classes: {e}")
    try:
        yield
    finally:
        if registered is not None:
            registered[0].pop(registered[1], None)
pass


def patch_vllm_transformers_backend_stock_classes():
    try:
        from vllm.model_executor.models.transformers import base as _base
    except Exception:
        return False
    Base = getattr(_base, "Base", None)
    if Base is None:
        return False
    if getattr(Base.__init__, "__unsloth_stock_hf_classes__", False):
        return True
    original_init = Base.__init__

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        vllm_config = kwargs.get("vllm_config", args[0] if args else None)
        config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
        trust_remote_code = getattr(getattr(vllm_config, "model_config", None), "trust_remote_code", False)
        if config is None or trust_remote_code:
            return original_init(self, *args, **kwargs)
        with _vllm_stock_hf_model_class(config):
            return original_init(self, *args, **kwargs)

    __init__.__unsloth_stock_hf_classes__ = True
    Base.__init__ = __init__
    return True
pass


def _stacked_moe_lora_class(model_type):
    """vLLM class to mark as 3D MoE LoRA, or None. Only transformers >= 5 stacks the experts into 3D tensors."""
    if model_type == "qwen3_moe":
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts  # noqa: F401
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeForCausalLM
        return Qwen3MoeForCausalLM
    if model_type == "deepseek_v2":
        from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Experts  # noqa: F401
        from vllm.model_executor.models.deepseek_v2 import DeepseekV2ForCausalLM
        return DeepseekV2ForCausalLM
    if model_type == "deepseek_v3":
        from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3Experts  # noqa: F401
        from vllm.model_executor.models.deepseek_v2 import DeepseekV3ForCausalLM
        return DeepseekV3ForCausalLM
    if model_type == "lfm2_moe":
        from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeExperts  # noqa: F401
        from vllm.model_executor.models.lfm2_moe import Lfm2MoeForCausalLM
        return Lfm2MoeForCausalLM
    return None
pass


_STACKED_MOE_LORA_MODEL_TYPES = ("qwen3_moe", "deepseek_v2", "deepseek_v3", "lfm2_moe")


def _vllm_moe_lora_layout(config):
    """(is_3d, gated) of the expert LoRA wrapper vLLM builds for this model, for the memory estimate."""
    # All Unsloth Zoo code licensed under LGPLv3
    text_config = getattr(config, "text_config", None) or config
    model_type = str(getattr(text_config, "model_type", None) or getattr(config, "model_type", None) or "")
    try:
        import inspect
        from vllm.lora.layers import fused_moe as vllm_fused_moe_lora
    except Exception:
        return False, True
    gated = True
    if model_type.startswith("nemotron_h"):
        # vLLM builds a single w13 slice for non-gated MoE only once it reads is_act_and_mul.
        try:
            gated = "is_act_and_mul" not in inspect.getsource(vllm_fused_moe_lora.FusedMoEWithLoRA.__init__)
        except Exception:
            gated = True
    if not hasattr(vllm_fused_moe_lora, "FusedMoE3DWithLoRA"): return False, gated
    if model_type.startswith("gemma4"): return True, gated
    if model_type in _STACKED_MOE_LORA_MODEL_TYPES:
        # 3D only where patch_vllm_stacked_moe_lora can mark it (transformers >= 5); else the registry's own flag.
        try:
            if _stacked_moe_lora_class(model_type) is not None: return True, gated
        except Exception:
            pass
    try:
        from vllm.model_executor.models.registry import ModelRegistry
        for arch in (getattr(config, "architectures", None) or getattr(text_config, "architectures", None) or ()):
            # Qwen4 MoE runs as Qwen4Exp on a vLLM without the Qwen4 MoE architecture (qwen4_moe_vllm_engine_args).
            cls = ModelRegistry._try_load_model_cls(arch) or \
                ModelRegistry._try_load_model_cls(_QWEN4_MOE_TO_QWEN4_EXP_ARCH.get(arch, arch))
            if cls is not None: return getattr(cls, "is_3d_moe_weight", False) is True, gated
    except Exception:
        pass
    return False, gated
pass


def patch_vllm_stacked_moe_lora(config):
    """Set is_3d_moe_weight so vLLM serves the stacked expert adapter; its 2D wrapper cannot (vllm-project/vllm#41754)."""
    # All Unsloth Zoo code licensed under LGPLv3
    model_type = getattr(getattr(config, "text_config", None) or config, "model_type", None)
    if model_type not in _STACKED_MOE_LORA_MODEL_TYPES: return False
    try:
        from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA  # noqa: F401
        cls = _stacked_moe_lora_class(model_type)
    except Exception as e:
        logger.info(f"Unsloth: not marking {model_type} as a 3D MoE LoRA model in vLLM: {e}")
        return False
    if getattr(cls, "is_3d_moe_weight", False) is not True:
        cls.is_3d_moe_weight = True
    return True
pass



# vLLM >= 0.16 (csrc/cumem_allocator.cpp) asks cuMemCreate for a FABRIC handle whenever the device reports fabric
# support, and on CUDA_ERROR_NOT_PERMITTED / NOT_SUPPORTED (no IMEX channel, i.e. every single-node box) creates
# again with a POSIX fd. It does that on every standby wake_up, and the refused attempt is the slow part: about
# 0.45 s per wake for a 16 GB KV cache on an L4. The refusal is fixed per process and device, so it is probed once
# here; afterwards the wake maps a POSIX fd handle directly with the flags vLLM's own fallback would use, and writes
# the handle back where vLLM's unmap_and_release reads it. Any failure falls back to vLLM's create_and_map.
_CUMEM_FAST_STATE = {}


def _cumem_driver():
    import ctypes
    state = _CUMEM_FAST_STATE
    if "lib" in state: return state["lib"]
    lib = None
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        lib = None
    state["lib"] = lib
    return lib
pass


def _cumem_prop(device, handle_type):
    import ctypes

    class _Location(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]

    class _AllocFlags(ctypes.Structure):
        _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                    ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]

    class _Prop(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int), ("location", _Location),
                    ("win32HandleMetaData", ctypes.c_void_p), ("allocFlags", _AllocFlags)]

    lib = _cumem_driver()
    prop = _Prop()
    prop.type = 1                      # CU_MEM_ALLOCATION_TYPE_PINNED
    prop.requestedHandleTypes = handle_type
    prop.location.type = 1             # CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device
    rdma = ctypes.c_int(0)
    # CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED = 110 (116 is the non-VMM attribute), as vLLM queries it
    if lib.cuDeviceGetAttribute(ctypes.byref(rdma), 110, device) == 0 and rdma.value:
        prop.allocFlags.gpuDirectRDMACapable = 1
    return prop
pass


def _cumem_fabric_refused(device):
    """True when this device reports fabric support but cuMemCreate refuses a FABRIC handle (vLLM then retries)."""
    import ctypes
    state = _CUMEM_FAST_STATE.setdefault("fabric_refused", {})
    if device in state: return state[device]
    refused = False
    lib = _cumem_driver()
    fab = ctypes.c_int(0)
    # CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED = 128
    if lib is not None and lib.cuDeviceGetAttribute(ctypes.byref(fab), 128, device) == 0 and fab.value:
        handle = ctypes.c_ulonglong(0)
        granularity = ctypes.c_size_t(0)
        prop = _cumem_prop(device, 8)  # CU_MEM_HANDLE_TYPE_FABRIC
        lib.cuMemGetAllocationGranularity(ctypes.byref(granularity), ctypes.byref(prop), 0)
        ret = lib.cuMemCreate(ctypes.byref(handle), ctypes.c_size_t(max(granularity.value, 1 << 21)),
                              ctypes.byref(prop), ctypes.c_ulonglong(0))
        if ret == 0:
            lib.cuMemRelease(handle)
        refused = ret in (800, 801)  # CUDA_ERROR_NOT_PERMITTED, CUDA_ERROR_NOT_SUPPORTED
    state[device] = refused
    return refused
pass


def _vllm_cumem_requests_fabric():
    # The FABRIC first attempt is in vLLM 0.16.0 and later; older vLLM creates with no handle type at all.
    state = _CUMEM_FAST_STATE
    if "requests_fabric" not in state:
        try:
            state["requests_fabric"] = Version(vllm_version) >= Version("0.16.0")
        except Exception:
            state["requests_fabric"] = False
    return state["requests_fabric"]
pass


def _cumem_create_and_map(handle, vllm_create_and_map):
    """vLLM's create_and_map, without the refused FABRIC attempt it repeats on every wake (see above)."""
    import ctypes
    if (
        os.environ.get("UNSLOTH_VLLM_STANDBY_FAST_WAKE", "1") == "0"
        or getattr(torch.version, "hip", None) is not None
        or not isinstance(handle, tuple) or len(handle) != 4
        or not _vllm_cumem_requests_fabric()
        or _cumem_driver() is None
    ):
        return vllm_create_and_map(handle)
    try:
        device, size, d_mem, p_handle = (int(x) for x in handle)
        if not p_handle or not _cumem_fabric_refused(device):
            return vllm_create_and_map(handle)
        lib = _cumem_driver()
        current = ctypes.c_void_p(0)
        if lib.cuCtxGetCurrent(ctypes.byref(current)) != 0 or not current.value:
            return vllm_create_and_map(handle)
        new_handle = ctypes.c_ulonglong(0)
        prop = _cumem_prop(device, 1)  # CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, vLLM's fallback
        if lib.cuMemCreate(ctypes.byref(new_handle), ctypes.c_size_t(size), ctypes.byref(prop), ctypes.c_ulonglong(0)) != 0:
            return vllm_create_and_map(handle)
        if lib.cuMemMap(ctypes.c_ulonglong(d_mem), ctypes.c_size_t(size), ctypes.c_size_t(0), new_handle, ctypes.c_ulonglong(0)) != 0:
            lib.cuMemRelease(new_handle)
            return vllm_create_and_map(handle)

        class _Location(ctypes.Structure):
            _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]

        class _Access(ctypes.Structure):
            _fields_ = [("location", _Location), ("flags", ctypes.c_int)]

        access = _Access()
        access.location.type, access.location.id, access.flags = 1, device, 3  # device, PROT_READWRITE
        if lib.cuMemSetAccess(ctypes.c_ulonglong(d_mem), ctypes.c_size_t(size), ctypes.byref(access), ctypes.c_size_t(1)) != 0:
            lib.cuMemUnmap(ctypes.c_ulonglong(d_mem), ctypes.c_size_t(size))
            lib.cuMemRelease(new_handle)
            return vllm_create_and_map(handle)
        # vLLM's unmap_and_release reads the handle through this pointer on the next sleep.
        ctypes.c_ulonglong.from_address(p_handle).value = new_handle.value
        _CUMEM_FAST_STATE["fast_maps"] = _CUMEM_FAST_STATE.get("fast_maps", 0) + 1
        return None
    except Exception:
        return vllm_create_and_map(handle)
pass


def patch_vllm_enable_sleep_mode():
    create_cpu_backup = release_cpu_backup = None
    if DEVICE_TYPE == "xpu":
        # Probe the module, not the version: nightly XPU builds before 0.23.0 ship it.
        try:
            from vllm.device_allocator.xpumem import (
                XpuMemAllocator as MemAllocator, AllocationData, unmap_and_release,
                create_and_allocate as create_and_map, _xpu_memcpy_sync,
                MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE,
            )
        except ImportError as e:
            raise RuntimeError(
                f"Unsloth: vLLM standby mode on XPU requires vLLM >= 0.23.0, but found {vllm_version}.\n"
                "Please update vLLM, or disable UNSLOTH_VLLM_STANDBY."
            ) from e
    else:
        # Every other device (incl. Ascend NPU) keeps the CUDA route it always took.
        import vllm.device_allocator.cumem as _cumem
        from vllm.device_allocator.cumem import CuMemAllocator as MemAllocator, AllocationData, libcudart
        # vLLM >= 0.35 moved the module level helpers onto CuMemAllocator as static methods.
        unmap_and_release = getattr(_cumem, "unmap_and_release", None) or MemAllocator._unmap_and_release
        create_and_map = getattr(_cumem, "create_and_map", None) or MemAllocator._create_and_map
        # vLLM > 0.35 frees a backup with cudaFreeHost: never hand it memory torch owns.
        if hasattr(libcudart, "cudaFreeHost"):
            create_cpu_backup = getattr(MemAllocator, "_create_cpu_backup", None)
            release_cpu_backup = getattr(MemAllocator, "_release_cpu_backup", None)
    try:
        from vllm.device_allocator import DEFERRABLE_TAGS
    except ImportError:
        DEFERRABLE_TAGS = ("weights", "kv_cache")
    try:
        from vllm.utils import is_pin_memory_available
    except:
        # in some newer versions, this is not available in vllm.utils
        from vllm.utils.platform_utils import is_pin_memory_available
    from typing import Optional, Union, Tuple, Any

    vllm_backup = create_cpu_backup is not None and release_cpu_backup is not None

    logger.info(f"Unsloth: Enabling vLLM standby mode")


    def _memcpy(dst_ptr, src_ptr, size_in_bytes, device, to_device):
        if DEVICE_TYPE == "xpu":
            kind = MEMCPY_HOST_TO_DEVICE if to_device else MEMCPY_DEVICE_TO_HOST
            _xpu_memcpy_sync(dst_ptr, src_ptr, size_in_bytes, kind, device)
        else:
            libcudart.cudaMemcpy(dst_ptr, src_ptr, size_in_bytes)

    def __init__(self):
        # Replica of CuMemAllocator.__init__() with a clearer error message only.
        for check in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF",):
            conf = os.environ.get(check, "")
            assert "expandable_segments:True" not in conf, \
                ("Standby mode is not supported with expandable segments.\n"
                f"Please set environment variable {check} without `expandable_segments:True`.\n"
                )

        self.pointer_to_data: dict[int, AllocationData] = {}
        self.current_tag: str = MemAllocator.default_tag
        self.allocator_and_pools: dict[str, Any] = {}
        if hasattr(self, '_python_malloc_callback'):
            # Newer vLLM exposes _python_malloc/free and assigns them to python_malloc/free; older versions do not, so
            # handle both (vllm-project/vllm commit 9dc30b7068ae07ceca89663e9f8403d00217256d).
            self.python_malloc_callback = self._python_malloc_callback
        if hasattr(self, '_python_free_callback'):
            self.python_free_callback = self._python_free_callback

    def sleep(
            self,
            offload_tags: Optional[Union[Tuple[str, ...],
                                            str]] = None,
            discardable = (),
            *args, **kwargs) -> None:
        """Sleep mode: offload allocations with offload_tags to CPU, discard the rest."""
        # vLLM >= 0.34 calls sleep() with discardable (weights vLLM may drop); Unsloth never
        # offloads weights (shared with training), so it's ignored; *args/**kwargs absorb new args.
        if offload_tags is None:
            # by default, allocated tensors are offloaded on sleep
            offload_tags = (MemAllocator.default_tag, )
        elif isinstance(offload_tags, str):
            offload_tags = (offload_tags, )

        assert isinstance(offload_tags, tuple)

        logger.debug(f'Sleeping allocator with tags: {offload_tags}')
        set_of_tags = set([data.tag for _, data in self.pointer_to_data.items()])
        logger.debug(f'Set of tags {set_of_tags} and len of data {len(self.pointer_to_data.items())}')

        self.print_memory_summary()
        cpu_offloads = 0
        true_offloads = 0
        total_offloads = 0

        for ptr, data in self.pointer_to_data.items():
            total_offloads += 1
            handle = data.handle
            if data.tag == 'weights':
                # Weights are unsloth-managed; don't offload/delete them here.
                continue
            if getattr(data, "is_asleep", False):
                # vLLM >= 0.34 tracks is_asleep; an already released handle must not be released twice.
                continue
            if data.tag in offload_tags:
                size_in_bytes = handle[1]
                if vllm_backup:
                    # Kept after a wake, as vLLM does: allocating pinned memory is slow.
                    cpu_backup_tensor = data.cpu_backup_tensor
                    if cpu_backup_tensor is None: cpu_backup_tensor = create_cpu_backup(size_in_bytes)
                else:
                    cpu_backup_tensor = torch.empty(
                        size_in_bytes,
                        dtype=torch.uint8,
                        device='cpu',
                        pin_memory=is_pin_memory_available())
                cpu_ptr = cpu_backup_tensor.data_ptr()
                _memcpy(cpu_ptr, ptr, size_in_bytes, handle[0], to_device = False)
                data.cpu_backup_tensor = cpu_backup_tensor
                cpu_offloads += 1
            elif vllm_backup and data.cpu_backup_tensor is not None:
                # Kept from an earlier sleep, stale now: a wake must not restore it.
                release_cpu_backup(data.cpu_backup_tensor)
                data.cpu_backup_tensor = None
            logger.debug(f"data's tag is {data.tag} and is offloaded to cpu? {data.tag in offload_tags}")

            unmap_and_release(handle)
            if hasattr(data, "is_asleep"):
                data.is_asleep = True
            true_offloads += 1
        pass

        logger.debug(f'CPU offloads {cpu_offloads} true offloads {true_offloads} total {total_offloads}')
        gc.collect()
        _device_empty_cache()
    pass

    def wake_up(self, tags: Optional[List[str]] = None) -> None:
        """Wake from sleep mode: reload offloaded data to GPU (tags, or all if None)."""
        delete_memory()
        for ptr, data in self.pointer_to_data.items():
            if data.tag == "weights":
                # Weights are unsloth-managed; don't onload/create them here.
                continue
            if hasattr(data, "is_asleep") and not data.is_asleep:
                # vLLM >= 0.34: still mapped, mapping it again would fail.
                continue
            # Non-deferrable tags must be restored here: vLLM's untagged wake_up is a no-op after TRL's staged wakes.
            if tags is None or data.tag in tags or data.tag not in DEFERRABLE_TAGS:
                handle = data.handle
                if DEVICE_TYPE == "xpu": create_and_map(handle)
                else: _cumem_create_and_map(handle, create_and_map)
                if hasattr(data, "is_asleep"):
                    data.is_asleep = False
                if data.cpu_backup_tensor is not None:
                    cpu_backup_tensor = data.cpu_backup_tensor
                    if cpu_backup_tensor is not None:
                        size_in_bytes = cpu_backup_tensor.numel(
                        ) * cpu_backup_tensor.element_size()
                        cpu_ptr = cpu_backup_tensor.data_ptr()
                        _memcpy(ptr, cpu_ptr, size_in_bytes, handle[0], to_device = True)
                        if not vllm_backup: data.cpu_backup_tensor = None
            pass
    pass

    def delete_memory():
        _device_empty_cache()
        gc.collect()
    pass

    def print_memory_summary(self):
        """Log total memory used by weights and KVCache allocations."""
        weights_total = 0
        kv_cache_total = 0
        kv_cache_count = 0
        weights_count  = 0
        for data in self.pointer_to_data.values():
            size = data.handle[1]
            if data.tag == "weights":
                weights_count += 1
                weights_total += size
            elif data.tag == "kv_cache":
                kv_cache_total += size
                kv_cache_count += 1
        logger.debug(f"Total weights memory: {weights_total / 1e9:.2f} GB for {weights_count} items")
        logger.debug(f"Total KVCache memory: {kv_cache_total / 1e9:.2f} GB for {kv_cache_count} items")
    pass

    def get_patched_generate(original_generate):
        # patch_vllm() runs on every load: a nested wrapper would wake_up() once per earlier load.
        if getattr(original_generate, "_unsloth_wake_on_generate", False):
            return original_generate
        def check_sleep_mode(self):
            engine = getattr(self, "llm_engine", self)
            return hasattr(engine, "vllm_config") and hasattr(engine.vllm_config, "model_config") and getattr(engine.vllm_config.model_config, "enable_sleep_mode", False)

        import functools
        @functools.wraps(original_generate)
        def new_generate(self, *args, **kwargs):
            # vLLM internally checks if wake_up is necessary before performing memory allocation.
            if check_sleep_mode(self):
                self.wake_up()
            return original_generate(self,*args, **kwargs)
        new_generate._unsloth_wake_on_generate = True
        return new_generate
    pass

    vllm.LLM.generate = get_patched_generate(vllm.LLM.generate)
    vllm.AsyncLLMEngine.generate = get_patched_generate(vllm.AsyncLLMEngine.generate)

    MemAllocator.__init__ = __init__
    MemAllocator.sleep = sleep
    MemAllocator.wake_up = wake_up
    MemAllocator.print_memory_summary = print_memory_summary
pass


# Shared by every wrapper patch_vllm_reset_caches_on_sleep installs (it runs on every load), so nesting is seen across them.
_VLLM_SLEEP_DEPTH = __import__("threading").local()


def _vllm_sleep_takes_mode(fn):
    try:
        return "mode" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _vllm_sleep_pause_kwargs(obj, takes_mode, args, kwargs):
    # vLLM 0.31 raises in sleep under R3 unless mode="keep" (guard dropped in 0.32, vllm#59060); Unsloth/TRL sleep after a finished rollout, so keep drops nothing.
    if not takes_mode or "mode" in kwargs or len(args) >= 2 or os.environ.get("UNSLOTH_VLLM_SLEEP_KEEP_MODE", "1") == "0":
        return kwargs
    engine = getattr(obj, "llm_engine", obj)
    aux = getattr(getattr(engine, "vllm_config", None), "aux_output_config", None)
    if not getattr(aux, "enabled", False):
        return kwargs
    from .routing_replay import _vllm_at_least
    if _vllm_at_least(0, 32):
        return kwargs
    return {**kwargs, "mode": "keep"}


def patch_vllm_reset_caches_on_sleep():
    # Vision GRPO + standby crashes: multimodal (P0/P1) and encoder caches hold GPU tensors that sleep() unmaps; reset
    # them before each sleep, while still mapped, or the next access faults or caches desync; no-op for text; wrap every
    # engine class so use_async/use_engine can't bypass it.
    import functools
    _warned = set()
    _sleep_depth = _VLLM_SLEEP_DEPTH

    def _reset_caches(obj):
        # reset_encoder_cache lives on llm_engine for LLM, on the engine itself otherwise.
        for owner, name in ((obj, "reset_mm_cache"),
                            (getattr(obj, "llm_engine", obj), "reset_encoder_cache")):
            fn = getattr(owner, name, None)
            if fn is None: continue
            try: fn()
            except Exception as e:
                # A reset that exists but throws can leave caches desynced; warn once.
                if name not in _warned:
                    _warned.add(name)
                    logger.warning(f"Unsloth: {name} pre-sleep failed (continuing): {e}")

    def _wrap_sleep(cls):
        if cls is None or getattr(cls, "_unsloth_reset_caches_on_sleep", False): return
        _orig_sleep = getattr(cls, "sleep", None)
        if _orig_sleep is None: return
        takes_mode = _vllm_sleep_takes_mode(_orig_sleep)
        @functools.wraps(_orig_sleep)
        def new_sleep(self, *args, **kwargs):
            kwargs = _vllm_sleep_pause_kwargs(self, takes_mode, args, kwargs)
            _reset_caches(self)
            # LLM.sleep calls llm_engine.sleep, which is wrapped too: one full collection per outermost sleep. A full
            # gc costs ~0.1 s per pass on a GRPO process heap, and standby sleeps every step.
            if getattr(_sleep_depth, "n", 0):
                return _orig_sleep(self, *args, **kwargs)
            gc.collect()
            _sleep_depth.n = 1
            try:
                return _orig_sleep(self, *args, **kwargs)
            finally:
                _sleep_depth.n = 0
        cls.sleep = new_sleep
        cls._unsloth_reset_caches_on_sleep = True

    for cls in (getattr(vllm, "LLM", None), getattr(vllm, "LLMEngine", None),
                getattr(vllm, "AsyncLLMEngine", None)):
        _wrap_sleep(cls)
    logger.info("Unsloth: patched vLLM sleep to reset multimodal/encoder caches.")
pass


# Standby keep-awake: a standby GRPO step is wake_up -> generate -> sleep -> train. Sleep unmaps the KV cache and runs
# gc + empty_cache, wake re-creates and maps every KV handle, and the emptied torch cache makes the next training step
# cudaMalloc its segments again: about 0.5-0.7 s per step (L4 / A100, Qwen3-0.6B). When the training step measurably
# fits in the memory left beside the mapped KV, keep vLLM awake instead. The first step always sleeps (it measures the
# training step), every step re-checks the fit against its own rollout size, and a step that does not fit sleeps as
# before. Only the sleep that ends a rollout may be skipped: the engine's owner (a trainer, TRL's VLLMGeneration) calling
# it from the same call that ran the generate. A skipped sleep still resets the prefix and encoder caches, as sleep does.
# Under torch.distributed every rank keeps vLLM awake or none does. A CUDA out of memory error while vLLM was kept awake
# turns keep-awake off for the rest of the process. Numerics are unchanged: sleep only unmaps memory.
# UNSLOTH_VLLM_STANDBY_KEEP_AWAKE=0 always sleeps.
_STANDBY_KEEP_AWAKE = {"kept_awake": 0, "slept": 0, "last": None, "announced": False, "disabled": None, "oom_mark": None}
_STANDBY_KEEP_AWAKE_SAFETY = 1.2
_STANDBY_KEEP_AWAKE_HISTORY = 16


def standby_keep_awake_stats():
    """Counters of the standby keep-awake decision: steps kept awake, steps slept, the last decision's inputs, and why
    keep-awake was turned off for this process (None while it is on)."""
    s = _STANDBY_KEEP_AWAKE
    return {"kept_awake": s["kept_awake"], "slept": s["slept"], "last": s["last"], "disabled": s.get("disabled")}
pass


def _standby_keep_awake_enabled():
    if DEVICE_TYPE != "cuda": return False
    return os.environ.get("UNSLOTH_VLLM_STANDBY_KEEP_AWAKE", "1").strip().lower() not in ("0", "false", "no", "off")
pass


def _standby_memory_point():
    """(reserved, all-time reserved peak, allocated) bytes on the current device, over every pool."""
    stats = torch.cuda.memory_stats()
    return (int(stats.get("reserved_bytes.all.current", 0)), int(stats.get("reserved_bytes.all.peak", 0)),
            int(stats.get("allocated_bytes.all.current", 0)))
pass


def _standby_pool_cache():
    """(default pool, private pools) cached but unallocated bytes on the current device. Only the default pool's large
    segments are cache the next training step allocates from; private pools (vLLM's cumem pool, the held cuBLAS
    workspace pool, CUDA graph pools) and segments without a pool id are reserved memory training cannot reuse."""
    device = torch.cuda.current_device()
    default, private = 0, 0
    for segment in torch.cuda.memory_snapshot():
        if segment.get("device", device) != device: continue
        total = int(segment.get("total_size", 0))
        cached = max(0, total - int(segment.get("active_size", total)))
        if tuple(segment.get("segment_pool_id", None) or (-1, -1)) == (0, 0):
            if segment.get("segment_type", "large") != "small": default += cached
        else:
            private += cached
    return default, private
pass


def _standby_pending(tokens, private_cached = None):
    """The start point of the coming training step's measurement."""
    _, peak, allocated = _standby_memory_point()
    if private_cached is None: private_cached = _standby_pool_cache()[1]
    return {"allocated": allocated, "peak": peak, "tokens": tokens, "private_cached": private_cached}
pass


def _standby_state(llm):
    """Per-engine measurements: one engine's training steps say nothing about another's memory."""
    state = getattr(llm, "_unsloth_standby_keep_awake_state", None)
    if state is None:
        state = {"measured": [], "pending": None, "rollout_shape": (0, 0, 0), "rollout_caller": None, "depth": 0}
        try: llm._unsloth_standby_keep_awake_state = state
        except Exception: pass
    return state
pass


def _standby_close_measurement(s):
    """At the first wake_up after a sleep or a kept-awake step: the training step's working set, from what was
    allocated when it started to torch's reserved high water during it. reserved only grows between the two points
    unless something empties the cache, so the high water is the later of now and the all-time peak when the step set
    a new peak; otherwise the step stayed under the old peak, which bounds it from above. Counting from allocated (not
    reserved) keeps the cached blocks a kept-awake step reuses in its working set, so the estimate never decays."""
    pend = s["pending"]
    if pend is None: return
    s["pending"] = None
    if pend["tokens"] <= 0: return  # no rollout since that sleep (the trainer's first sleep at init): nothing trained
    reserved, peak, _ = _standby_memory_point()
    high = max(reserved, peak) if peak > pend["peak"] else max(reserved, pend["peak"])
    # reserved also holds the private pools' cache, which is not the step's working set; only what stayed cached
    # through the step is taken out, so a private cache that grew or shrank during it never shrinks the estimate
    private = min(pend.get("private_cached", 0), _standby_pool_cache()[1])
    s["measured"].append((max(0, high - pend["allocated"] - private), pend["tokens"]))
    del s["measured"][:-_STANDBY_KEEP_AWAKE_HISTORY]
pass


def _standby_fits(s, tokens, cache):
    """True when the coming training step, scaled to this rollout's padded size, fits in the memory training can use
    (device free memory plus the reusable default-pool `cache`) with the safety factor and a margin, judged from this
    engine's training steps measured so far."""
    if not s["measured"]: return False, None
    device_free, total = torch.cuda.mem_get_info()
    free, total = int(device_free) + cache, int(total)
    need = _STANDBY_KEEP_AWAKE_SAFETY * max(g * max(1.0, tokens / t) for g, t in s["measured"])
    margin = max(1 << 30, int(0.05 * total))
    info = {"need_gb": round(need / 1e9, 3), "free_gb": round(free / 1e9, 3), "cache_gb": round(cache / 1e9, 3),
            "margin_gb": round(margin / 1e9, 3), "rollout_tokens": tokens}
    return need + margin <= free, info
pass


def _standby_rollout_shape(outputs, shape = (0, 0, 0)):
    # Trainers pad prompts and completions separately per rollout: size by the maxima, not per row.
    rows, prompt_max, completion_max = shape
    for out in outputs if isinstance(outputs, (list, tuple)) else ():
        prompt = len(getattr(out, "prompt_token_ids", None) or ())
        for completion in getattr(out, "outputs", None) or ():
            rows += 1
            prompt_max = max(prompt_max, prompt)
            completion_max = max(completion_max, len(getattr(completion, "token_ids", None) or ()))
    return rows, prompt_max, completion_max
pass


def _standby_rollout_tokens(outputs, shape = (0, 0, 0)):
    rows, prompt_max, completion_max = _standby_rollout_shape(outputs, shape)
    return rows * (prompt_max + completion_max)
pass


_STANDBY_OWNER_DEPTH = 16


def _standby_owner_call(llm):
    """(frame id, code) of the call driving this engine: the nearest calling frame that is a method of the object
    owning the engine (self.llm is llm: TRL / Unsloth trainers, TRL's VLLMGeneration), looking past wrappers such as
    Unsloth's generation hooks. None for anything else: a resume, a user's own generate or sleep, a callback. The
    rollout's generate and its sleep run in that one live frame, so (id, code) cannot match a later call."""
    frame = sys._getframe(1)
    for _ in range(_STANDBY_OWNER_DEPTH):
        if frame is None or frame.f_code.co_name == "<module>": return None
        code = frame.f_code
        try:
            # a method's own self, not one a closure (a lambda, a nested hook) captured
            owner = frame.f_locals.get("self", None) if "self" in code.co_varnames[:code.co_argcount] else None
            if owner is not None and owner is not llm and getattr(owner, "llm", None) is llm:
                return id(frame), code
        except Exception:
            pass
        frame = frame.f_back
    return None
pass


def _standby_oom_count():
    return int(torch.cuda.memory_stats().get("num_ooms", 0))
pass


def _standby_check_oom(stats):
    """Turn keep-awake off for this process when the allocator ran out of memory while vLLM was kept awake (the mark
    is set by a kept-awake decision and cleared by a real sleep)."""
    mark = stats.get("oom_mark")
    if mark is None or stats.get("disabled"): return
    try: ooms = _standby_oom_count()
    except Exception: return
    if ooms > mark:
        stats["disabled"] = "out of memory while vLLM was kept awake"
        print("Unsloth: Standby saw a CUDA out of memory error while vLLM was kept awake between steps, so vLLM "
              "now sleeps after every rollout for the rest of this run.")
pass


def _standby_world_agrees(fits):
    """Every rank keeps vLLM awake or none does. Each rank reaches this at the same rollout-ending sleep."""
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1: return fits, None
    backend = str(dist.get_backend()).lower()
    device = torch.device("cuda", torch.cuda.current_device()) if "nccl" in backend else torch.device("cpu")
    flag = torch.tensor([1 if fits else 0], dtype = torch.int32, device = device)
    dist.all_reduce(flag, op = dist.ReduceOp.MIN)
    return bool(int(flag.item())), dist.get_world_size()
pass


def _standby_skip_resets(llm):
    """What a level >= 1 sleep resets besides unmapping: the prefix cache (vLLM) and the encoder cache (Unsloth's
    sleep wrapper), so a kept-awake step never reuses KV or vision embeddings computed before the weights changed.
    False when the prefix cache could not be reset: then vLLM really sleeps."""
    engine = getattr(llm, "llm_engine", llm)
    fn = getattr(engine, "reset_encoder_cache", None)
    if fn is not None:
        try: fn()
        except Exception: return False
    fn = getattr(llm, "reset_prefix_cache", None)
    if fn is None: return False
    try: result = fn()
    except Exception: return False
    # vLLM 0.11.x drops the scheduler's bool (None); a reset only fails while requests run, and none do here
    return result is None or bool(result)
pass


def patch_vllm_standby_keep_awake():
    """Wrap vllm.LLM sleep / wake_up / generate / chat (outermost) with the standby keep-awake decision."""
    LLM = getattr(vllm, "LLM", None)
    if LLM is None or getattr(LLM, "_unsloth_standby_keep_awake", False): return
    import functools
    stats = _STANDBY_KEEP_AWAKE
    _orig_sleep, _orig_wake_up = LLM.sleep, LLM.wake_up

    def _counting(original):
        @functools.wraps(original)
        def call(self, *args, **kwargs):
            s = _standby_state(self)
            outermost = s.get("depth", 0) == 0
            if outermost:
                try: s["rollout_caller"] = _standby_owner_call(self)
                except Exception: s["rollout_caller"] = None
            s["depth"] = s.get("depth", 0) + 1
            try:
                outputs = original(self, *args, **kwargs)
            finally:
                s["depth"] -= 1
            if outermost:
                try: s["rollout_shape"] = _standby_rollout_shape(outputs, s.get("rollout_shape", (0, 0, 0)))
                except Exception: pass
            return outputs
        return call

    @functools.wraps(_orig_sleep)
    def sleep(self, *args, **kwargs):
        level = kwargs.get("level", args[0] if args else 1)
        try: level = int(level)
        except Exception: level = 1
        _standby_check_oom(stats)
        if level < 1:
            # level 0 only pauses scheduling: always honour it, and let its wake_up reach vLLM to resume
            self._unsloth_standby_awake = False
            return _orig_sleep(self, *args, **kwargs)
        # Only the sleep that ends a rollout may be skipped: the owner's call that ran the generate. The trainer's
        # first sleep, a resume, a user freeing the GPU, a callback: vLLM always sleeps.
        s = _standby_state(self)
        tokens = _standby_rollout_tokens((), s.get("rollout_shape", (0, 0, 0)))
        s["rollout_shape"] = (0, 0, 0)
        caller, s["rollout_caller"] = s.get("rollout_caller"), None
        rollout_end = caller is not None
        if rollout_end:
            try: rollout_end = caller == _standby_owner_call(self)
            except Exception: rollout_end = False
        # Identical on every rank (env, device, call site), so every rank takes part in the agreement below.
        enabled = rollout_end and _standby_keep_awake_enabled()
        fits, info = False, None
        s["pending"] = None
        if enabled:
            try:
                _standby_close_measurement(s)
                cache, private = _standby_pool_cache()
                if tokens > 0 and not stats.get("disabled"):
                    fits, info = _standby_fits(s, tokens, cache)
                s["pending"] = _standby_pending(tokens, private)
            except Exception as e:
                fits, info = False, {"error": repr(e)}
            if fits and not _standby_skip_resets(self):
                fits, info = False, dict(info or {}, error = "prefix cache reset failed")
            try:
                fits, world = _standby_world_agrees(fits)
                if world is not None: info = dict(info or {}, world_size = world)
            except Exception as e:
                fits, info = False, dict(info or {}, error = repr(e))
            stats["last"] = dict(info or {}, kept_awake = bool(fits))
        if fits:
            stats["kept_awake"] += 1
            try: stats["oom_mark"] = _standby_oom_count()
            except Exception: stats["oom_mark"] = None
            self._unsloth_standby_awake = True
            if not stats["announced"]:
                stats["announced"] = True
                print(f"Unsloth: Standby keeps vLLM awake between steps: training fits beside it "
                      f"(needs about {info['need_gb']:.1f} GB, {info['free_gb']:.1f} GB free). "
                      f"Set UNSLOTH_VLLM_STANDBY_KEEP_AWAKE=0 to always sleep.")
            return None
        if enabled: stats["slept"] += 1
        self._unsloth_standby_awake = False
        stats["oom_mark"] = None
        result = _orig_sleep(self, *args, **kwargs)
        if s["pending"] is not None:
            # Measure the training step from after the sleep released the KV and emptied the cache.
            try:
                s["pending"] = _standby_pending(s["pending"]["tokens"])
            except Exception:
                s["pending"] = None
        return result

    @functools.wraps(_orig_wake_up)
    def wake_up(self, *args, **kwargs):
        s = _standby_state(self)
        try: _standby_close_measurement(s)
        except Exception: s["pending"] = None
        if getattr(self, "_unsloth_standby_awake", False):
            # Never slept: nothing to map back, and vLLM would only warn that the executor is not sleeping.
            return True
        return _orig_wake_up(self, *args, **kwargs)

    for name in ("generate", "chat"):
        if getattr(LLM, name, None) is not None:
            setattr(LLM, name, _counting(getattr(LLM, name)))
    LLM.sleep, LLM.wake_up = sleep, wake_up
    LLM._unsloth_standby_keep_awake = True
    logger.info("Unsloth: standby keeps vLLM awake between steps when training fits beside it.")
pass


# device index -> [MemPool, held tensors]: workspaces vLLM's CUDA graphs replay into, never freed.
_VLLM_CUBLAS_WORKSPACES = {}
_VLLM_CUBLAS_WORKSPACE_WARNED = set()


def _free_pool_blocks(pool, device):
    blocks = []
    for segment in torch.cuda.memory._snapshot()["segments"]:
        if segment.get("device", device.index) != device.index or tuple(segment.get("segment_pool_id", ())) != tuple(pool.id):
            continue
        address = segment["address"]
        small = segment.get("segment_type", "large") == "small"
        for block in segment["blocks"]:
            if block["state"] == "inactive": blocks.append((address, block["size"], segment.get("stream", 0), small))
            address += block["size"]
    return sorted(blocks, key = lambda x: -x[1])
pass


_SMALL_ALLOCATION = 1 << 20


def _hold_pool_blocks(pool, device, streams, use_mem_pool):
    # A free block is reused only on its own stream, and a small segment only for <=1 MiB requests (the cuBLASLt
    # workspace lives in one): allocate each block on its stream, in pieces that fit.
    held, missed = [], 0
    for address, size, stream, small in _free_pool_blocks(pool, device):
        stream = streams.get(stream) or torch.cuda.ExternalStream(stream, device = device)
        with torch.cuda.stream(stream), use_mem_pool(pool, device = device), torch.inference_mode(False):
            at = address
            while at < address + size:
                piece = min(address + size - at, _SMALL_ALLOCATION) if small else size
                tensor = torch.empty(piece, dtype = torch.uint8, device = device)
                missed += tensor.data_ptr() != at
                held.append(tensor)
                at += piece
    return held, missed
pass


def _cublas_workspaces_into(pool, device, use_mem_pool):
    with use_mem_pool(pool, device = device), torch.inference_mode(False):
        a = torch.ones(16, 64, device = device, dtype = torch.float16)
        b = torch.ones(64, 32, device = device, dtype = torch.float16)
        bias = torch.zeros(32, device = device, dtype = torch.float16)
        torch.mm(a, b)
        torch.addmm(bias, a, b)
        del a, b, bias
pass


def _cublas_workspace_cached():
    # torch >= 2.15 allocates cuBLAS(Lt) workspaces per call unless TORCH_CUBLAS_WORKSPACE_CACHE=1 (pytorch#194311):
    # a captured call's workspace then lives in the graph's own pool, so there is nothing to hold.
    if Version(torch_version.split("+")[0]) < Version("2.15.0"): return True
    return os.environ.get("TORCH_CUBLAS_WORKSPACE_CACHE", "0").strip().lower() in ("1", "true", "yes", "on")
pass


def _capture_holds_workspace(runner):
    # Dual-batch overlap captures on worker threads with their own handles and streams: left as vLLM ships it.
    return not getattr(getattr(runner, "parallel_config", None), "use_ubatching", False)
pass


@contextlib.contextmanager
def _vllm_cublas_workspace_held(enabled = True):
    """vLLM's CUDA graphs bake in the capture stream's cuBLAS workspace (split-K for decode GEMMs).
    _cuda_clearCublasWorkspaces (called by Inductor CUDA graph trees) frees it, so replays then write into memory
    the trainer owns or empty_cache unmapped (illegal address). Allocate it in a private pool and hold it forever."""
    # All Unsloth Zoo code licensed under LGPLv3
    MemPool = getattr(torch.cuda, "MemPool", None)
    use_mem_pool = getattr(torch.cuda, "use_mem_pool", None)
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    graphs = getattr(torch.cuda, "graphs", None)
    CUDAGraph = getattr(graphs, "CUDAGraph", None)
    original = getattr(CUDAGraph, "capture_begin", None)
    backend = getattr(torch.cuda, "get_allocator_backend", None)
    if not enabled or not _cublas_workspace_cached() or not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None or \
            MemPool is None or use_mem_pool is None or clear is None or original is None or \
            getattr(original, "_unsloth_cublas_workspace", False) or \
            (backend is not None and backend() != "native"):
        yield False
        return
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        held = _VLLM_CUBLAS_WORKSPACES.get(device.index)
        if held is None: held = _VLLM_CUBLAS_WORKSPACES[device.index] = [MemPool(), []]
    except Exception as error:
        if device.index not in _VLLM_CUBLAS_WORKSPACE_WARNED:
            _VLLM_CUBLAS_WORKSPACE_WARNED.add(device.index)
            logger.info(f"Unsloth: could not pin the cuBLAS workspace for vLLM CUDA graphs ({error!r}).")
        yield False
        return
    pool = held[0]
    seen = {}
    owner = threading.get_ident()

    @functools.wraps(original)
    def capture_begin(self, *args, **kwargs):
        stream = torch.cuda.current_stream()
        if threading.get_ident() == owner and stream.device == device and stream.cuda_stream not in seen:
            try:
                # Old holds return once a capture runs; graphs replay serially on one stream.
                if not seen: held[1] = []
                clear()
                _cublas_workspaces_into(pool, stream.device, use_mem_pool)
                seen[stream.cuda_stream] = stream
            except Exception as error:
                if device.index not in _VLLM_CUBLAS_WORKSPACE_WARNED:
                    _VLLM_CUBLAS_WORKSPACE_WARNED.add(device.index)
                    logger.info(f"Unsloth: could not pin the cuBLAS workspace for vLLM CUDA graphs ({error!r}).")
        return original(self, *args, **kwargs)
    capture_begin._unsloth_cublas_workspace = True

    CUDAGraph.capture_begin = capture_begin
    try:
        yield True
    finally:
        CUDAGraph.capture_begin = original
        if seen:
            try:
                torch.cuda.synchronize(device)
                clear()
                with torch.cuda.device(device):
                    held[1], missed = _hold_pool_blocks(pool, device, seen, use_mem_pool)
                if missed and device.index not in _VLLM_CUBLAS_WORKSPACE_WARNED:
                    _VLLM_CUBLAS_WORKSPACE_WARNED.add(device.index)
                    logger.info(f"Unsloth: {missed} cuBLAS workspace blocks of vLLM CUDA graphs were not held in place.")
            except Exception as error:
                if device.index not in _VLLM_CUBLAS_WORKSPACE_WARNED:
                    _VLLM_CUBLAS_WORKSPACE_WARNED.add(device.index)
                    logger.info(f"Unsloth: could not hold the cuBLAS workspace of vLLM CUDA graphs ({error!r}).")
pass


def patch_vllm_graph_capture():
    """Temporarily disable gc.collect to speed up CUDA graph capture with torch.compile."""
    from contextlib import contextmanager
    import gc
    import time
    from functools import wraps

    # Called unconditionally from patch_vllm(); vllm is bound only inside the module-level find_spec guard, so without vLLM the version read would NameError.
    try:
        import vllm
    except ImportError:
        return

    @contextmanager
    def suppress_gc_collect():
        original_gc_collect = gc.collect
        gc.collect = lambda: None
        try:
            yield
        finally:
            gc.collect = original_gc_collect
    pass

    def wrap(load, tag, gc_cleanup = True, absent_ok = None):
        try:
            cls, log = load()
            original = cls.capture_model
            # patch_vllm() runs on every fast_inference load: nesting would repeat the cleanup per load.
            if getattr(original, "_unsloth_graph_capture", False): return
            log.info(f"Unsloth: Patching vLLM {tag} graph capture")

            if not gc_cleanup:
                @wraps(original)
                def capture_model(self, *args, **kwargs):
                    with _vllm_cublas_workspace_held(_capture_holds_workspace(self)):
                        return original(self, *args, **kwargs)
                capture_model._unsloth_graph_capture = True
                cls.capture_model = capture_model
                return

            @wraps(original)
            def capture_model(self, *args, **kwargs):
                log.info(f"Unsloth: Running patched vLLM {tag} `capture_model`.")
                start_time = time.perf_counter()
                with _vllm_cublas_workspace_held(_capture_holds_workspace(self)), suppress_gc_collect():
                    result = original(self, *args, **kwargs)
                log.info(
                    f"Unsloth: Patched vLLM {tag} graph capture finished in %.0f secs.",
                    time.perf_counter() - start_time,
                )
                collect_garbage(passes = 2, after = _device_empty_cache)
                return result
            pass
            capture_model._unsloth_graph_capture = True
            cls.capture_model = capture_model
        except ModuleNotFoundError as e:
            # vLLM 0.34 removed the V1 runner module; Model Runner V2 is patched instead.
            if absent_ok is None or e.name != absent_ok:
                print(f"Unsloth: Could not patch vLLM {tag.upper()} graph capture: {e}")
        except Exception as e:
            print(f"Unsloth: Could not patch vLLM {tag.upper()} graph capture: {e}")
    pass

    def load_v1():
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner, logger
        return GPUModelRunner, logger

    def load_v2():
        # Model Runner V2 is not a V1 subclass.
        from vllm.v1.worker.gpu import model_runner
        log = getattr(model_runner, "logger", None)
        if log is None:
            from vllm.logger import init_logger
            log = init_logger("vllm.v1.worker.gpu.model_runner")
        return model_runner.GPUModelRunner, log

    def load_v0():
        from vllm.worker.model_runner import GPUModelRunnerBase, logger
        return GPUModelRunnerBase, logger

    try:
        has_v2 = importlib.util.find_spec("vllm.v1.worker.gpu.model_runner") is not None
    except (ImportError, ValueError):
        has_v2 = False
    wrap(load_v1, "v1", absent_ok = "vllm.v1.worker.gpu_model_runner" if has_v2 else None)
    if has_v2:
        wrap(load_v2, "v2", gc_cleanup = False)
    # vLLM v0 is deprecated in vLLM v0.11.0.
    if Version(vllm.__version__) < Version("0.11.0"):
        wrap(load_v0, "v0")
pass


_DENSE_LORA_SHRINK_ARGS = (
    "inputs", "lora_a_weights", "output_tensor", "token_lora_mapping", "token_indices_sorted_by_lora_ids",
    "num_tokens_per_lora", "lora_token_start_loc", "lora_ids", "no_lora_flag_cpu", "num_active_loras", "scaling",
)
_DENSE_LORA_EXPAND_ARGS = (
    "inputs", "lora_b_weights", "output_tensor", "token_lora_mapping", "token_indices_sorted_by_lora_ids",
    "num_tokens_per_lora", "lora_token_start_loc", "lora_ids", "no_lora_flag_cpu", "num_active_loras",
    "offset_start", "add_inputs",
)
_DENSE_LORA_STATS = {"dense": 0, "triton": 0}
_DENSE_LORA_CAPABILITY = {}


def _dense_lora_enabled(inputs, weights):
    """Auto mode only takes the matmul path on pre-Ampere cards (T4, V100), where vLLM's Triton kernels cost more than the base decode step."""
    mode = os.environ.get("UNSLOTH_VLLM_DENSE_LORA", "auto").strip().lower()
    if mode in ("0", "false", "off", "no"): return False
    if not inputs.is_cuda or len(weights) == 0: return False
    if any(w.size(0) != 1 or w.dtype not in (torch.float16, torch.bfloat16) for w in weights): return False
    if mode in ("1", "true", "on", "yes"): return True
    index = inputs.device.index if inputs.device.index is not None else torch.cuda.current_device()
    capability = _DENSE_LORA_CAPABILITY.get(index)
    if capability is None:
        capability = _DENSE_LORA_CAPABILITY[index] = torch.cuda.get_device_capability(index)
    # ROCm reports gfx versions as capabilities: keep vLLM's kernels there.
    return torch.version.hip is None and capability[0] < 8
pass


def _dense_lora_weight(weight):
    return weight.reshape(weight.shape[-2], weight.shape[-1])
pass


_DENSE_LORA_MM_FP32 = [True]


def _dense_lora_mm_fp32(a, b):
    # fp32 output like vLLM's shrink kernel: an fp16 product above 65504 must not become inf before scaling.
    if a.is_cuda and _DENSE_LORA_MM_FP32[0]:
        try:
            return torch.mm(a, b, out_dtype = torch.float32)
        except torch.cuda.OutOfMemoryError:
            # OOM says nothing about out_dtype support; the fp32 copies below need more memory.
            raise
        except (TypeError, RuntimeError, NotImplementedError):
            _DENSE_LORA_MM_FP32[0] = False
    return torch.mm(a.float(), b.float()) if a.dtype == torch.float16 else torch.mm(a, b)
pass


def _dense_lora_shrink(inputs, lora_a_weights, output_tensor, token_lora_mapping, no_lora_flag_cpu, scaling):
    if inputs.size(0) == 0 or no_lora_flag_cpu.item(): return
    inputs = inputs.contiguous()
    # Select, not multiply: an fp16 product that overflows on a row without a LoRA must still give 0.
    inactive = (token_lora_mapping < 0).unsqueeze(1)
    scale = inputs.new_full((inputs.size(0), 1), scaling, dtype = torch.float32)
    for i, weight in enumerate(lora_a_weights):
        out = output_tensor[i]
        torch.mul(_dense_lora_mm_fp32(inputs, _dense_lora_weight(weight).t()), scale, out = out)
        out.masked_fill_(inactive, 0)
pass


def _dense_lora_expand(inputs, lora_b_weights, output_tensor, token_lora_mapping, no_lora_flag_cpu, offset_start, add_inputs):
    if no_lora_flag_cpu.item(): return
    mask = (token_lora_mapping >= 0).unsqueeze(1)
    offset = offset_start
    for i, weight in enumerate(lora_b_weights):
        weight = _dense_lora_weight(weight)
        size = weight.size(0)
        x = inputs[i].masked_fill(~mask, 0).to(weight.dtype)
        out = output_tensor[:, offset:offset + size]
        if add_inputs and out.dtype == weight.dtype:
            out.addmm_(x, weight.t())
        elif add_inputs:
            # fp32 outputs: add the low-precision product, as vLLM's kernel does.
            out.add_(torch.mm(x, weight.t()))
        else:
            out.copy_(torch.where(mask, torch.mm(x, weight.t()), out))
        offset += size
    pass
pass


def patch_vllm_dense_single_lora():
    """Always installed so the compiled graph does not depend on the card; the choice is made inside the op."""
    try:
        import vllm.lora.punica_wrapper.punica_gpu as punica_gpu
        from vllm.lora.ops.triton_ops import lora_shrink_op, lora_expand_op
    except Exception:
        return
    if getattr(punica_gpu, "_unsloth_dense_lora", False): return
    original_shrink = getattr(lora_shrink_op, "_lora_shrink", None)
    original_expand = getattr(lora_expand_op, "_lora_expand", None)
    if original_shrink is None or original_expand is None: return
    try:
        shrink_args = tuple(inspect.signature(original_shrink).parameters)
        expand_args = tuple(inspect.signature(original_expand).parameters)
    except (TypeError, ValueError):
        return
    shrink_split_k = shrink_args == _DENSE_LORA_SHRINK_ARGS + ("split_k_reduction",)
    if (shrink_args != _DENSE_LORA_SHRINK_ARGS and not shrink_split_k) or expand_args != _DENSE_LORA_EXPAND_ARGS: return
    # vLLM 0.16 passes num_active_loras as an int; leave those builds unpatched.
    for fn in (original_shrink, original_expand):
        if inspect.signature(fn).parameters["num_active_loras"].annotation not in (torch.Tensor, "torch.Tensor"): return
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        try:
            from vllm.utils import direct_register_custom_op
        except ImportError:
            return
    try:
        from vllm import envs as vllm_envs
        batch_invariant = bool(getattr(vllm_envs, "VLLM_BATCH_INVARIANT", False))
    except Exception:
        batch_invariant = False

    def _shrink(args, scaling, extra):
        inputs, lora_a_weights, output_tensor, token_lora_mapping = args[:4]
        if (not batch_invariant and extra.get("split_k_reduction", "atomic") == "atomic"
                and inputs.dtype == lora_a_weights[0].dtype and _dense_lora_enabled(inputs, lora_a_weights)):
            _DENSE_LORA_STATS["dense"] += 1
            return _dense_lora_shrink(inputs, lora_a_weights, output_tensor, token_lora_mapping, args[8], scaling)
        _DENSE_LORA_STATS["triton"] += 1
        return original_shrink(*args, scaling, **extra)
    pass

    if shrink_split_k:
        def unsloth_lora_shrink(
            inputs: torch.Tensor,
            lora_a_weights: List[torch.Tensor],
            output_tensor: torch.Tensor,
            token_lora_mapping: torch.Tensor,
            token_indices_sorted_by_lora_ids: torch.Tensor,
            num_tokens_per_lora: torch.Tensor,
            lora_token_start_loc: torch.Tensor,
            lora_ids: torch.Tensor,
            no_lora_flag_cpu: torch.Tensor,
            num_active_loras: torch.Tensor,
            scaling: float,
            split_k_reduction: str = "atomic",
        ) -> None:
            return _shrink((
                inputs, lora_a_weights, output_tensor, token_lora_mapping, token_indices_sorted_by_lora_ids,
                num_tokens_per_lora, lora_token_start_loc, lora_ids, no_lora_flag_cpu, num_active_loras,
            ), scaling, {"split_k_reduction": split_k_reduction})
    else:
        def unsloth_lora_shrink(
            inputs: torch.Tensor,
            lora_a_weights: List[torch.Tensor],
            output_tensor: torch.Tensor,
            token_lora_mapping: torch.Tensor,
            token_indices_sorted_by_lora_ids: torch.Tensor,
            num_tokens_per_lora: torch.Tensor,
            lora_token_start_loc: torch.Tensor,
            lora_ids: torch.Tensor,
            no_lora_flag_cpu: torch.Tensor,
            num_active_loras: torch.Tensor,
            scaling: float,
        ) -> None:
            return _shrink((
                inputs, lora_a_weights, output_tensor, token_lora_mapping, token_indices_sorted_by_lora_ids,
                num_tokens_per_lora, lora_token_start_loc, lora_ids, no_lora_flag_cpu, num_active_loras,
            ), scaling, {})
    pass

    def unsloth_lora_expand(
        inputs: torch.Tensor,
        lora_b_weights: List[torch.Tensor],
        output_tensor: torch.Tensor,
        token_lora_mapping: torch.Tensor,
        token_indices_sorted_by_lora_ids: torch.Tensor,
        num_tokens_per_lora: torch.Tensor,
        lora_token_start_loc: torch.Tensor,
        lora_ids: torch.Tensor,
        no_lora_flag_cpu: torch.Tensor,
        num_active_loras: torch.Tensor,
        offset_start: int = 0,
        add_inputs: bool = False,
    ) -> None:
        if not batch_invariant and _dense_lora_enabled(inputs, lora_b_weights):
            _DENSE_LORA_STATS["dense"] += 1
            return _dense_lora_expand(
                inputs, lora_b_weights, output_tensor, token_lora_mapping, no_lora_flag_cpu, offset_start, add_inputs,
            )
        _DENSE_LORA_STATS["triton"] += 1
        return original_expand(
            inputs, lora_b_weights, output_tensor, token_lora_mapping, token_indices_sorted_by_lora_ids,
            num_tokens_per_lora, lora_token_start_loc, lora_ids, no_lora_flag_cpu, num_active_loras,
            offset_start = offset_start, add_inputs = add_inputs,
        )
    pass

    def fake_shrink(*args, **kwargs): return None
    def fake_expand(*args, **kwargs): return None
    try:
        direct_register_custom_op(
            op_name = "unsloth_lora_shrink", op_func = unsloth_lora_shrink,
            mutates_args = ["output_tensor"], fake_impl = fake_shrink,
        )
        direct_register_custom_op(
            op_name = "unsloth_lora_expand", op_func = unsloth_lora_expand,
            mutates_args = ["output_tensor"], fake_impl = fake_expand,
        )
        punica_gpu.lora_shrink = torch.ops.vllm.unsloth_lora_shrink
        punica_gpu.lora_expand = torch.ops.vllm.unsloth_lora_expand
        punica_gpu._unsloth_dense_lora = True
    except Exception as e:
        logger.info(f"Unsloth: Could not install the single-adapter LoRA matmul path in vLLM: {e}")
pass


def patch_vllm_processed_logprobs_fast_path():
    # V1 drops FlashInfer engine-wide under processed_logprobs; V2 only on logprob steps, as here.
    try:
        from vllm.v1.sample.sampler import Sampler
        from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler
    except Exception:
        return
    if hasattr(Sampler.forward, "_unsloth_processed_fast_path"): return
    original_forward = Sampler.forward

    @functools.wraps(original_forward)
    def forward(self, logits, sampling_metadata, *args, **kwargs):
        if (
            str(getattr(self, "logprobs_mode", "")).startswith("processed_")
            and kwargs.get("logprobs_mode_override") is None
            and len(args) < 2
            and getattr(sampling_metadata, "max_num_logprobs", 0) is None
            and not getattr(sampling_metadata, "logprob_token_ids", None)
        ):
            fast = self.__dict__.get("_unsloth_raw_topk_topp_sampler")
            if fast is None:
                try:
                    fast = TopKTopPSampler("raw_logprobs")
                    if hasattr(self.topk_topp_sampler, "use_fp64_gumbel"):
                        fast.use_fp64_gumbel = self.topk_topp_sampler.use_fp64_gumbel
                except Exception:
                    fast = False
                self.__dict__["_unsloth_raw_topk_topp_sampler"] = fast
            if fast is False:
                return original_forward(self, logits, sampling_metadata, *args, **kwargs)
            processed = self.topk_topp_sampler
            self.topk_topp_sampler = fast
            try:
                return original_forward(self, logits, sampling_metadata, *args, **kwargs)
            finally:
                self.topk_topp_sampler = processed
        return original_forward(self, logits, sampling_metadata, *args, **kwargs)

    forward._unsloth_processed_fast_path = True
    Sampler.forward = forward
pass


# GRPO IS correction: temperature-scaled logprobs from before min_p / top_k / top_p, so the trainer skips
# rebuilding the kept set (+27% to +67% s/step on Qwen3-0.6B).
# "calls" counts swapped logprobs; "unfiltered" counts steps passed through because no top_k / top_p / min_p was
# active, where the processed logprobs already are the untruncated ones.
UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS = {"on": False, "installed": False, "calls": 0, "unfiltered": 0}
_UNTRUNCATED_CAPTURE = {"on": False, "scaled": None}


def patch_vllm_untruncated_logprobs():
    """Patch vLLM V1/V2 samplers (0.11 to 0.34+) to return pre-truncation log_softmax(logits / T)."""
    state = UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS
    if state["installed"]:
        return True
    capture = _UNTRUNCATED_CAPTURE
    installed = False
    try:
        from vllm.v1.sample.sampler import Sampler as V1Sampler
    except Exception:
        V1Sampler = None
    if V1Sampler is not None and hasattr(V1Sampler, "apply_temperature") and hasattr(V1Sampler, "sample"):
        descriptor = V1Sampler.__dict__["apply_temperature"]
        is_static = isinstance(descriptor, staticmethod)
        original_temperature = descriptor.__func__ if is_static else descriptor
        original_sample = V1Sampler.sample

        def v1_unfiltered(sampling_metadata):
            # No top_k / top_p and min_p as vLLM's only argmax-invariant processor with no request using it: the
            # processed logprobs are log_softmax(logits / T) already. Anything unknown takes the capture path.
            if getattr(sampling_metadata, "top_k", True) is not None or getattr(sampling_metadata, "top_p", True) is not None:
                return False
            processors = getattr(getattr(sampling_metadata, "logitsprocs", None), "argmax_invariant", None)
            if processors is None:
                return False
            return all(
                type(processor).__name__ == "MinPLogitsProcessor" and getattr(processor, "min_p_count", 1) == 0
                for processor in processors
            )

        # Static from vLLM 0.11.2, instance method on 0.11.0.
        def apply_temperature(*args, **kwargs):
            out = original_temperature(*args, **kwargs)
            if capture["on"]:
                capture["scaled"] = out.clone()
            return out

        @functools.wraps(original_sample)
        def sample(self, logits, sampling_metadata, *args, **kwargs):
            mode = str(kwargs.get("logprobs_mode_override") or self.logprobs_mode)
            if not (
                state["on"] and mode in ("processed_logprobs", "processed_logits")
                and getattr(sampling_metadata, "max_num_logprobs", None) is not None
                # Token-specific logprobs (generative scoring) are gathered elsewhere on some versions.
                and not getattr(sampling_metadata, "logprob_token_ids", None)
            ):
                return original_sample(self, logits, sampling_metadata, *args, **kwargs)
            if v1_unfiltered(sampling_metadata):
                state["unfiltered"] += 1
                return original_sample(self, logits, sampling_metadata, *args, **kwargs)
            capture.update(on = True, scaled = None)
            try:
                sampled, processed = original_sample(self, logits, sampling_metadata, *args, **kwargs)
                scaled = capture["scaled"]
            finally:
                capture.update(on = False, scaled = None)
            if processed is not None and scaled is not None and scaled.shape == processed.shape:
                processed = torch.log_softmax(scaled, dim = -1) if mode == "processed_logprobs" else scaled
                state["calls"] += 1
            return sampled, processed

        V1Sampler.apply_temperature = staticmethod(apply_temperature) if is_static else apply_temperature
        V1Sampler.sample = sample
        installed = True
    try:
        import vllm.v1.worker.gpu.sample.sampler as v2_sampler
        from vllm.v1.worker.gpu.sample.states import SamplingStates
    except Exception:
        v2_sampler = None
    score_name = None
    if v2_sampler is not None:
        score_name = next(
            (n for n in ("compute_topk_scores", "compute_topk_logprobs") if hasattr(v2_sampler, n)), None
        )
    if score_name is not None and hasattr(SamplingStates, "apply_min_p") and hasattr(v2_sampler, "Sampler"):
        original_min_p = SamplingStates.apply_min_p
        original_call = v2_sampler.Sampler.__call__
        original_score = getattr(v2_sampler, score_name)

        @functools.wraps(original_min_p)
        def apply_min_p(self, logits, *args, **kwargs):
            # V2 applies temperature in place just before min_p, then top_k / top_p.
            if capture["on"]:
                capture["scaled"] = logits.clone()
            return original_min_p(self, logits, *args, **kwargs)

        def wants_logprobs(sampler, input_batch):
            idx = getattr(input_batch, "idx_mapping_np", None)
            try:
                if hasattr(sampler, "get_logprobs_dims"):
                    return sampler.get_logprobs_dims(idx) is not None
                from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
                return sampler.sampling_states.max_num_logprobs(idx) != NO_LOGPROBS
            except Exception:
                return True

        def v2_unfiltered(sampler, input_batch):
            # Every request of the batch at vLLM's no-op top_k (vocab_size), top_p (1) and min_p (0).
            idx = getattr(input_batch, "idx_mapping_np", None)
            if idx is None:
                return False
            try:
                states = sampler.sampling_states
                return bool(
                    (states.min_p.np[idx] == 0.0).all()
                    and (states.top_p.np[idx] == 1.0).all()
                    and (states.top_k.np[idx] == states.vocab_size).all()
                )
            except Exception:
                return False

        @functools.wraps(original_call)
        def __call__(self, *args, **kwargs):
            input_batch = args[1] if len(args) > 1 else kwargs.get("input_batch")
            if not (
                state["on"] and str(getattr(self, "logprobs_mode", "")) in ("processed_logprobs", "processed_logits")
                and wants_logprobs(self, input_batch)
            ):
                return original_call(self, *args, **kwargs)
            if v2_unfiltered(self, input_batch):
                state["unfiltered"] += 1
                return original_call(self, *args, **kwargs)
            capture.update(on = True, scaled = None)
            try:
                return original_call(self, *args, **kwargs)
            finally:
                capture.update(on = False, scaled = None)

        @functools.wraps(original_score)
        def score(logits, *args, **kwargs):
            scaled = capture["scaled"]
            if capture["on"] and scaled is not None and scaled.shape == logits.shape:
                logits = scaled
                state["calls"] += 1
            return original_score(logits, *args, **kwargs)

        SamplingStates.apply_min_p = apply_min_p
        v2_sampler.Sampler.__call__ = __call__
        setattr(v2_sampler, score_name, score)
        installed = True
    state["installed"] = installed
    return installed
pass


def _vllm_engine_speculative(llm):
    engine = getattr(llm, "llm_engine", None)
    config = getattr(engine, "vllm_config", None)
    return getattr(config, "speculative_config", None) is not None
pass


def set_vllm_untruncated_logprobs(on, llm = None):
    """Toggle untruncated logprobs; off for speculative engines (rejection sampler uses truncated logits)."""
    state = UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS
    on = bool(on) and os.environ.get("UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS", "1") != "0"
    on = on and not (llm is not None and _vllm_engine_speculative(llm))
    state["on"] = on and patch_vllm_untruncated_logprobs()
    return state["on"]
pass


def patch_vllm(debug = True):
    # Disable vLLM multiprocessing so we can access model_executor.
    logger.info(f'Unsloth: Patching vLLM')
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if debug or os.getenv("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        os.environ["VLLM_LOGGING_LEVEL"] = "INFO"
    patch_vllm_set_inductor_config()
    patch_bitsandbytes_quant_state()
    patch_vllm_bitsandbytes()
    patch_vllm_lora_tokenizer()
    patch_vllm_lora_load_tensors()
    patch_vllm_untiled_moe_experts()
    patch_vllm_transformers_attention_interface()
    patch_vllm_transformers_backend_class_isolation()
    patch_vllm_transformers_backend_stock_classes()
    # Match load_vllm's standby check (UNSLOTH_VLLM_STANDBY != "0") so any truthy value installs the sleep and cache-reset patches, not just "1".
    if os.getenv("UNSLOTH_VLLM_STANDBY", "0") != "0":
        if Version("0.10.0") <= Version(vllm_version) < Version("0.11.0"):
            raise RuntimeError(
                "Unsloth: vLLM 0.10.x crashes with std::bad_alloc when standby mode is "
                "enabled due to insufficient memory headroom in CuMemAllocator.\n"
                "Please update vLLM: pip install --upgrade vllm>=0.11.2"
            )
        if Version("0.14.0") <= Version(vllm_version) < Version("0.15.0"):
            raise RuntimeError(
                "Unsloth: vLLM 0.14.x has a known bug (cudaErrorIllegalAddress) in "
                "CuMemAllocator during sleep/wake cycles which crashes standby mode.\n"
                "Please update vLLM: pip install --upgrade vllm>=0.15.1"
            )
        logger.info(f'Unsloth: Patching vLLM to enable standby.')
        patch_vllm_enable_sleep_mode()
        patch_vllm_reset_caches_on_sleep()
        patch_vllm_standby_keep_awake()
    patch_vllm_graph_capture()
    patch_vllm_dense_single_lora()
    patch_vllm_processed_logprobs_fast_path()
    global LORA_REQUEST_ID
    LORA_REQUEST_ID = 1
    _RESERVED_LORA_IDS.clear()
pass


def vllm_dynamic_quant_supported(
    model_name,
    config,
) -> bool:
    # All Unsloth Zoo code licensed under LGPLv3

    # Dynamic quants are unsupported when only some modules within a layer are quantized.
    if not model_name.lower().endswith("unsloth-bnb-4bit"): return True
    if "quantization_config" not in config: return True

    llm_int8_skip_modules = config.quantization_config.get("llm_int8_skip_modules", {})
    if _is_gemma4_config(config) and _get_gemma4_bnb_skip_module_aliases(config.quantization_config) is not None:
        return True

    # Keep only layer-level skip modules (model.layers.1.mlp, .self_attn), not deeper ones like model.layers.27.mlp.gate_proj.
    parent_llm_int8_skip_modules = []
    for module in llm_int8_skip_modules:
        if re.search(r"[\d]\.[^\.]{1,}$", module) or "." not in module:
            parent_llm_int8_skip_modules.append(module)
    pass

    parent_llm_int8_skip_modules = set(parent_llm_int8_skip_modules)
    find_regex = "|".join(re.escape(x) for x in parent_llm_int8_skip_modules)
    find_regex = re.compile(find_regex)

    for module in llm_int8_skip_modules:
        if find_regex.search(module) is None: return False
    return True
pass


def _get_multimodal_engine_args(config, is_vision_model):
    if is_deepseek_v41_config(config):
        return deepseek_v41_engine_args(config, is_vision_model)
    if is_inkling2_config(config):
        return inkling2_engine_args(config, is_vision_model)
    # Audio = 0: profiling the Gemma-4 audio tower aborts with Unsloth's compiled audio modules.
    # Other audio models (Gemma3n, Qwen2-Audio) keep vLLM's default audio quota.
    limits = {"image": 1, "video": 0}
    is_gemma4 = _is_gemma4_config(config)
    if is_gemma4 and getattr(config, "audio_config", None) is not None:
        limits["audio"] = 0
    if is_vision_model:
        return {"limit_mm_per_prompt": limits}
    if not is_gemma4:
        return {}
    # language_model_only is in vLLM's AOT cache key but zeroed limit_mm_per_prompt is not, so a multimodal run would
    # reload a cached artifact and crash (vllm-project/vllm issue/PR 50891).
    limits["audio"] = 0
    return {"language_model_only": True, "limit_mm_per_prompt": limits}
pass


def _get_gemma4_bnb_skip_module_aliases(quantization_config):
    if not isinstance(quantization_config, dict):
        return None
    skip_modules = quantization_config.get("llm_int8_skip_modules", None)
    if skip_modules is None:
        return None

    aliases = set(skip_modules)
    for module in skip_modules:
        if module.startswith("model.language_model."):
            text_module = module[len("model.language_model."):]
            aliases.add("model." + text_module)
            aliases.add("language_model.model." + text_module)
        elif module.startswith("language_model.model."):
            aliases.add("model." + module[len("language_model.model."):])
    if len(aliases) == len(skip_modules):
        return None

    quantization_config = quantization_config.copy()
    quantization_config["llm_int8_skip_modules"] = sorted(aliases)
    return quantization_config
pass


def _quantization_config_as_dict(quantization_config):
    if quantization_config is None or isinstance(quantization_config, dict): return quantization_config
    to_dict = getattr(quantization_config, "to_dict", None)
    return to_dict() if callable(to_dict) else quantization_config


def get_vllm_state_dict(
    llm,
    return_state_dict = False,
    config = None,
    is_vision_model = False,
    load_in_fp8 = False,
):
    # no_grad for torchao: inference_mode hits a subclass bug (pytorch/pytorch issue 164872).
    if get_quant_type(config) == "torchao" or load_in_fp8:
        ctx_manager = torch.no_grad()
    else:
        ctx_manager = torch.inference_mode()
    with ctx_manager:
        return _get_vllm_state_dict(llm, return_state_dict, config, is_vision_model)


def _block_scale_rows(start, end, block_size):
    """Scale rows for weight rows [start, end) of a fused block-FP8 projection.

    The rebuilt layer indexes scales from its own row 0, so a slice is only representable when it
    starts on a block boundary, or sits inside one block (a block shared by small projections then
    goes to each of them). A slice starting mid-block and crossing into the next would get the wrong
    scale for its later rows, so it is refused rather than rebuilt wrongly."""
    first, last = start // block_size, (end - 1) // block_size
    if start % block_size != 0 and first != last:
        raise ValueError(
            f"Unsloth: a fused block FP8 slice [{start}, {end}) starts inside a {block_size}-row block and "
            f"crosses into the next one, which cannot be rebuilt with per-block scales."
        )
    return first, last + 1
pass


def _block_scale_grid_matches(weight_shape, scale_shape, block_size):
    """A block FP8 scale grid has ceil(dim / block) entries per dimension, so a dimension smaller
    than (or not a multiple of) its block still gets one scale for the partial block."""
    (a, b), (p, q) = tuple(weight_shape), tuple(scale_shape)
    return -(-a // block_size[0]) == p and -(-b // block_size[1]) == q
pass


def _is_vllm_mla_attention(attn):
    """vLLM's DeepseekV2MLAAttention (DeepSeek-V2 / V3, Kimi, GLM-4.7-Flash, ...): kv_b_proj, no fused qkv_proj."""
    return attn is not None and hasattr(attn, "kv_b_proj") and not hasattr(attn, "qkv_proj")
pass


def extract_mla_attention(attn, prefix, get_state_dict, state_dict):
    """Alias one vLLM MLA attention onto HF DeepSeek names as row views. q_lora_rank set: vLLM's fused_qkv_a_proj
    is [q_a_proj | kv_a_proj_with_mqa]; None: q_proj. W_UK_T / W_UV are derived from kv_b_proj after load."""
    name = type(attn).__name__
    mla = getattr(attn, "mla_attn", None)
    if getattr(attn, "indexer", None) is not None or getattr(mla, "is_sparse", False) \
        or getattr(getattr(mla, "mla_attn", None), "is_sparse", False):
        raise NotImplementedError(
            f"Unsloth: fast_inference = True does not support {name} with a sparse attention indexer "
            "(DeepSeek-V3.2 / GLM-5 DSA) yet. Load with fast_inference = False."
        )
    fused = getattr(attn, "fused_qkv_a_proj", None)
    if fused is not None:
        widths = getattr(getattr(fused, "base_layer", fused), "output_sizes", None)
        if widths is None or len(widths) != 2:
            raise NotImplementedError(
                f"Unsloth: fast_inference cannot split {prefix}.fused_qkv_a_proj (output sizes {widths}); "
                "load with fast_inference = False."
            )
        get_state_dict(f"{prefix}.q_a_proj",           0, state_dict, fused)
        get_state_dict(f"{prefix}.kv_a_proj_with_mqa", 1, state_dict, fused)
    else:
        for proj in ("q_a_proj", "kv_a_proj_with_mqa"):
            if getattr(attn, proj, None) is not None:
                get_state_dict(f"{prefix}.{proj}", 0, state_dict, getattr(attn, proj), slice_weights = False)
    has_q_a = fused is not None or getattr(attn, "q_a_proj", None) is not None
    q_names = ("q_b_proj",) if has_q_a else ("q_proj",)
    for proj in q_names + ("kv_b_proj", "o_proj"):
        module = getattr(attn, proj, None)
        if module is None:
            raise NotImplementedError(
                f"Unsloth: fast_inference cannot find {prefix}.{proj} in vLLM's {name}; "
                "load with fast_inference = False."
            )
        get_state_dict(f"{prefix}.{proj}", 0, state_dict, module, slice_weights = False)
    # q_a_layernorm / kv_a_layernorm come through the layernorm templates.
pass


def _get_vllm_state_dict(llm, return_state_dict = False, config = None, is_vision_model = False):
    # All Unsloth Zoo code licensed under LGPLv3
    # Unmerges vLLM modules and returns HF equivalent state_dict
    try:
        llm_engine = getattr(llm, "llm_engine", getattr(llm, "engine", llm))
        if hasattr(llm_engine, "engine_core"):
            # V1 engine via engine_core (multiprocessing disabled by patch_vllm)
            vllm_internals = llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner.model
        else:
            # V0 engine - direct access
            vllm_internals = llm_engine.model_executor.driver_worker.model_runner.model
    except:
        # Newer vLLM must use collective_rpc
        try:
            vllm_state_dict = {}
            gpu_ids = llm.collective_rpc("report_device_id", args = tuple())
            weights = llm.collective_rpc("get_weight_ipc_handles", args = tuple())[0]
            weights = weights[gpu_ids[0]]
            for weight_name, (to_cuda_fx, cuda_data,) in weights.items():
                vllm_state_dict[weight_name] = to_cuda_fx(*cuda_data)
            pass
            raise NotImplementedError("Unsloth: Currently vLLM RPC is not yet fully enabled!")
        except Exception as e:
            raise RuntimeError(f"Unsloth: Cannot get internal vLLM states with error = {str(e)}")
    pass

    assert(config is not None)

    tp_group = _vllm_tp_group()
    if tp_group is not None:
        _check_vllm_tp_state_dict_model(vllm_internals, config, is_vision_model)

    if is_deepseek_v41_config(config):
        # Native-name views of vLLM's DeepSeek-V4.1 text model (unsloth_zoo/vllm_deepseek_v41.py)
        quant_state_dict = get_deepseek_v41_vllm_state_dict(vllm_internals, config)
        return (quant_state_dict if return_state_dict else None), quant_state_dict
    if is_inkling2_config(config):
        # transformers-name views of vLLM's native Inkling 2 (unsloth_zoo/vllm_inkling2.py)
        quant_state_dict = get_inkling2_vllm_state_dict(vllm_internals, config)
        return (quant_state_dict if return_state_dict else None), quant_state_dict

    # Read model_type before reassigning config below
    model_type = getattr(config, "model_type", "causal_lm")

    # text_config holds vocab_size etc; keep original config for model_type
    text_config = getattr(config, "text_config", config)

    vocab_size = text_config.vocab_size

    state_dict = OrderedDict()
    quant_state_dict = OrderedDict()

    # AMD ROCm (gfx9xx), XPU and NPU: SM architecture (SM80/SM90) concepts don't apply.
    # CUTLASS block FP8 and DeepGEMM are NVIDIA Hopper (SM90) only.
    if not is_hip() and DEVICE_TYPE not in ("xpu", "npu"):
        capability = torch.cuda.get_device_capability()
        sm_cap = capability[0] * 10 + capability[1]
    else:
        sm_cap = 0  # Not applicable on AMD/XPU; gates all SM90-specific paths


    try:
        # vLLM removed the Hopper weight-scale transpose; check whether the
        # weight-process function still transposes before we do.
        # https://github.com/vllm-project/vllm/pull/28431
        # https://github.com/vllm-project/vllm/commit/f9a4087182ffcd9404779fcda876f820b3b26d5f#diff-cce58c0ceb6a9b15a01f117d734b93736acc25ed89921c2eacc58ea05bd34d0eL1155-L1157
        from vllm.model_executor.layers.quantization.utils.fp8_utils import maybe_post_process_fp8_weight_block
        from inspect import getsource
        needs_transpose_check = 'layer.weight_scale.data.T.contiguous()' in getsource(maybe_post_process_fp8_weight_block)
    except Exception as e:
        logger.info(f"Unsloth: Could not import vLLM fp8_utils: {e}")
        needs_transpose_check = False

    is_deep_gemm_supported = False
    cutlass_block_fp8_supported = False
    if needs_transpose_check:
        try:
            from vllm.utils.deep_gemm import is_deep_gemm_supported as vllm_is_deep_gemm_supported
            is_deep_gemm_supported = vllm_is_deep_gemm_supported()
        except Exception as e:
            logger.info(f"Unsloth: Could not import vLLM deep_gemm: {e}")

        try:
            cutlass_block_fp8_supported = torch.ops._C.cutlass_scaled_mm_supports_block_fp8(sm_cap)
        except Exception as e:
            logger.info(f"Unsloth: Could not import vLLM cutlass_block_fp8_supported: {e}")
        pass

    def get_state_dict(prefix, kk, state_dict, proj, slice_weights=True, slice_index=-1):
        proj = getattr(proj, "base_layer", proj)
        if getattr(proj, "_unsloth_nvfp4_ct", None) is not None:
            # NVFP4: vLLM's weight is in its kernel layout; hand out the compressed-tensors tensors kept at load.
            _nvfp4_ct_state_dict(proj, prefix, kk, slice_weights, state_dict, quant_state_dict)
            return
        if "CompressedTensorsW4A4Fp4" in type(getattr(proj, "scheme", None)).__name__:
            raise NotImplementedError(
                f"Unsloth: vLLM converted the NVFP4 layer {prefix} without keeping its compressed-tensors "
                "weights, so training cannot share it. Load it through Unsloth's fast_inference loader."
            )
        qweight = proj.weight

        # Slicing offsets
        output_sizes = getattr(proj, "output_sizes", None)
        tp_split = _vllm_tp_proj_split(proj) if tp_group is not None else None
        if tp_split is not None and (
            getattr(qweight, "bnb_quant_state", None) is not None or not qweight.dtype.is_floating_point
            or qweight.dtype.itemsize < 2
        ):
            raise NotImplementedError(
                f"Unsloth: {prefix} is a quantized shard of a tensor parallel vLLM engine; only 16-bit weights "
                "can be shared at tensor_parallel_size > 1."
            )
        if tp_split == "col" and output_sizes is not None:
            # output_sizes are the whole model's; this rank holds output_partition_sizes rows of each.
            full_sizes = list(output_sizes)
            output_sizes = list(proj.output_partition_sizes)
        if output_sizes is not None:
            dim_offsets = np.cumsum([0] + output_sizes)
        else:
            dim_offsets = [0, qweight.shape[0]]

        _fp8_method = getattr(proj, "quant_method", None)
        if "Fp8" in type(_fp8_method).__name__ and (
            type(getattr(_fp8_method, "fp8_linear", None)).__name__ in _VLLM_REPACKING_FP8_BLOCK_KERNELS
            or (not qweight.dtype.is_floating_point and (
                getattr(_fp8_method, "use_marlin", False) or isinstance(getattr(proj, "weight_block_size", None), (list, tuple))
            ))
        ):
            raise _vllm_fp8_repacked_weight_error(prefix, proj, qweight)

        ## FP8 weights (BlockQuantized only for now)
        if qweight.dtype == torch.float8_e4m3fn:
            qweight.requires_grad_(False)
            if hasattr(proj, 'weight_scale'):
                weight_scale = proj.weight_scale
            elif hasattr(proj, 'weight_scale_inv'):
                weight_scale = proj.weight_scale_inv
            else:
                raise ValueError(f"Unsloth: Cannot find weight scale for FP8 weight {prefix}")

            offsets = [0] + proj.logical_widths # [q, k, v] sizes
            offsets = np.cumsum(offsets)
            dim_offsets = offsets
            scale_suffix = '.weight_scale'
            if weight_scale.ndim < 2 and weight_scale.numel() == 1:
                weight_scale = weight_scale.reshape(1, 1).expand(qweight.shape[1], 1).contiguous()
            if weight_scale.ndim == 2:
                # A block scale over in_features <= block is [n, 1] like per-row, so check vLLM's block flag first.
                is_block_quant = isinstance(getattr(proj, "weight_block_size", None), (list, tuple))
                if is_block_quant or weight_scale.shape[1] > 1:
                    # Block quantized: 2D weight scale. vLLM stores it transposed
                    # vs what HF expects (e.g. qwen3 qkv [6144,4096], scale.T [48,32]).
                    scale_suffix = '.weight_scale_inv'
                    block_size = proj.weight_block_size[0]
                    is_compressed_linear = "CompressedTensors" in str(type(getattr(proj, 'quant_method', None)))
                    if is_compressed_linear:
                        # Compressed linear keeps weight_scale (no _inv) untransposed.
                        scale_suffix = '.weight_scale'
                    elif needs_transpose_check:
                        should_use_deepgemm = is_deep_gemm_supported and getattr(proj, "orig_dtype", torch.bfloat16) == torch.bfloat16 and qweight.shape[0] % 128 == 0 and qweight.shape[1] % 128 == 0
                        if sm_cap==90 and cutlass_block_fp8_supported and not should_use_deepgemm:
                            # On H100 the scale is transposed vs HF (L4 isn't); mirror vLLM's checks.
                            # https://github.com/vllm-project/vllm/blob/294c805f1df9ddf62c2290989710da9d48ab4973/vllm/model_executor/layers/quantization/utils/fp8_utils.py#L1172-L1179
                            weight_scale = weight_scale.T
                            logger.info(f"Unsloth: Transposed weight scale for {prefix} for weight shape {qweight.shape} and scale shape {weight_scale.shape}")
                    pass
                    # Sanity check against wrongly sliced [0, x] weights
                    assert _block_scale_grid_matches(qweight.shape, weight_scale.shape, proj.weight_block_size), f"Unsloth: vLLM weight for {prefix} has unexpected weight shape {qweight.shape} and scale {weight_scale.shape} and block size {proj.weight_block_size}"
                else:
                    # Dynamic (per row/column) quant: scale [n,1], weight [4096,6144];
                    # transpose then slice.
                    qweight = qweight.T
                    block_size = 1

                if slice_weights:
                    lo, hi = _block_scale_rows(offsets[kk], offsets[kk + 1], block_size)
                    weight_scale = weight_scale[lo : hi]

            if slice_weights:
                weight = qweight[offsets[kk] : offsets[kk + 1]]
            else:
                weight = qweight

            state_dict[prefix + scale_suffix] = weight_scale
            quant_state_dict[prefix + scale_suffix] = weight_scale
        # Handle quantized weights
        elif (quant_states := getattr(qweight, "bnb_quant_state", None)) is not None:
            offsets = qweight.bnb_shard_offsets
            if slice_weights:
                weight = qweight[offsets[kk] : offsets[kk + 1]]
                quant_state_dict[prefix + ".weight.quant_state"] = quant_states[kk]
                quant_state = quant_states[kk].as_dict(packed = True)
                for k, v in quant_state.items():
                    state_dict[prefix + ".weight." + k] = v
            else:
                weight = qweight
                quant_state_dict[prefix + ".weight.quant_state"] = quant_states[0]
                quant_state = quant_states[0].as_dict(packed = True)
                for k, v in quant_state.items():
                    state_dict[prefix + ".weight." + k] = v
        else:
            # Normal FP16 weights
            qweight.requires_grad_(False)
            if slice_weights:
                weight = qweight[dim_offsets[kk] : dim_offsets[kk + 1]]
            else:
                weight = qweight
            if tp_split in ("col", "row") and os.environ.get("UNSLOTH_VLLM_TP_ALIAS", "1") == "0":
                weight = weight.clone()
            if tp_split == "vocab":
                head_view = _vllm_vocab_head_view(proj, prefix, qweight, tp_group)
                weight = _gather_vllm_vocab_parallel(proj, qweight, tp_group) if head_view is None else head_view
            elif tp_split == "col":
                rows = full_sizes[kk] if (slice_weights and getattr(proj, "output_sizes", None) is not None) \
                    else int(proj.output_size)
                if rows != weight.shape[0] * tp_group.world_size:
                    raise NotImplementedError(
                        f"Unsloth: {prefix} holds {weight.shape[0]} of {rows} rows on this tensor parallel rank, "
                        f"not 1 / {tp_group.world_size} of them (replicated key / value heads?)."
                    )
                _tag_vllm_tp_view(weight, 0, (rows, weight.shape[1]), tp_group)
            elif tp_split == "row":
                _tag_vllm_tp_view(weight, 1, (weight.shape[0], int(proj.input_size)), tp_group)

        # Truncate embedding / lm_head to vocab_size; mllama prefers
        # org_vocab_size (= text_config.vocab_size + 8).
        # https://github.com/huggingface/transformers/blob/1cea763ba422b83778a8db0374ea90f43b09992b/src/transformers/models/mllama/modeling_mllama.py#L1147
        shrink_size = getattr(proj,"org_vocab_size", vocab_size)
        # Nemotron-H's HF name is model.embeddings
        is_vocab = "embed_tokens" in prefix or "lm_head" in prefix or prefix.endswith(".embeddings")
        if shrink_size and is_vocab:
            if weight.shape[0] > shrink_size:
                weight = weight[:shrink_size]

        state_dict[prefix + ".weight"] = weight
        quant_state_dict[prefix + ".weight"] = weight

        # Handle bias
        bias = getattr(proj, "bias", None)
        if bias is not None:
            bias.requires_grad_(False)
            if slice_weights:
                bias_tensor = bias[dim_offsets[kk] : dim_offsets[kk + 1]]
            else:
                bias_tensor = bias
            if tp_split == "vocab":
                bias_tensor = _gather_vllm_vocab_parallel(proj, bias, tp_group)
            elif tp_split == "col":
                _tag_vllm_tp_view(bias_tensor, 0, (weight._unsloth_vllm_tp[1][0],), tp_group)
            # A row parallel bias is whole on every rank (vLLM adds it once, after the reduce).

            # Apply vocab_size truncation for bias as well
            if shrink_size is not None and is_vocab:
                if bias_tensor.shape[0] > shrink_size:
                    bias_tensor = bias_tensor[:shrink_size]

            state_dict[prefix + ".bias"] = bias_tensor
            quant_state_dict[prefix + ".bias"] = bias_tensor
    pass

    if _is_gemma4_config(config):
        num_kv_shared_layers = getattr(text_config, "num_kv_shared_layers", 0) or 0
        num_hidden_layers = getattr(text_config, "num_hidden_layers", 0) or 0
        gemma4_kv_shared_layers = set(range(
            max(num_hidden_layers - num_kv_shared_layers, 0),
            num_hidden_layers,
        ))
    else:
        gemma4_kv_shared_layers = set()

    # Embedding
    if hasattr(vllm_internals, "model") and hasattr(vllm_internals.model, "text_model"):
        # Idefics3 nests the text model at model.text_model
        vllm_text_model = vllm_internals.model.text_model
        vllm_text_model_prefix = "model.text_model"
    elif hasattr(vllm_internals, "model"): # Standard Language models
        vllm_text_model = vllm_internals.model
        vllm_text_model_prefix = "model"
        if model_type == "muse_glimmer" and hasattr(config, "text_config"):
            # vLLM keeps MuseGlimmer's text model at .model; HF nests it at model.language_model
            vllm_text_model_prefix = "model.language_model"
    elif hasattr(vllm_internals, "language_model"):
        # Llama 3.2 / Gemma 3 / Qwen 2.5 VL keep the text model in model.language_model.model
        if not is_vision_model and not hasattr(config, "text_config"):
            vllm_text_model_prefix = "model"
        else:
            vllm_text_model_prefix = "model.language_model"
        vllm_text_model = vllm_internals.language_model.model
    else:
        raise RuntimeError(f'Unsloth: Cannot find vllm_internal_model!')

    embed_tokens = vllm_text_model.embed_tokens
    embed_name = "embeddings" if model_type == "nemotron_h" else "embed_tokens"
    get_state_dict(f"{vllm_text_model_prefix}.{embed_name}", 0, state_dict, embed_tokens, slice_weights=False)

    layer_config = get_model_layer_config()

    packed_modules_mapping = getattr(vllm_internals, "packed_modules_mapping", None)

    def _is_fused_module(name: str) -> bool:
        if packed_modules_mapping is None:
            return False
        packed = packed_modules_mapping.get(name)
        return isinstance(packed, (list, tuple)) and len(packed) == 1 and packed[0] == name

    # Qwen3.8-Flash-Next: hyper-connections, PLE and the QSA indexer (vllm_qwen4_exp)
    is_qwen4_exp = is_qwen4_exp_config(config)

    # All layers
    skipped_layernorms = []
    for kk in range(len(vllm_text_model.layers)):
        layer = vllm_text_model.layers[kk]
        if _is_vllm_mla_attention(getattr(layer, "self_attn", None)):
            extract_mla_attention(layer.self_attn, f"{vllm_text_model_prefix}.layers.{kk}.self_attn", get_state_dict, state_dict)
        elif hasattr(layer, "self_attn"):
            prefix = f"{vllm_text_model_prefix}.layers.{kk}.self_attn"
            # vLLM >= 0.30 builds Gemma-4 KV-shared layers with q_proj only.
            qkv_proj = getattr(layer.self_attn, "qkv_proj", None)
            # LFM2 names the attention output projection out_proj
            o_proj_name = "o_proj" if hasattr(layer.self_attn, "o_proj") else "out_proj"
            o_proj = getattr(layer.self_attn, o_proj_name)

            use_fused_qkv = _is_fused_module("qkv_proj")
            if qkv_proj is None:
                get_state_dict(f"{prefix}.q_proj", 0, state_dict, layer.self_attn.q_proj)
                # Separate q / k / v linears (vLLM Transformers backend); Gemma-4 KV-shared layers have q_proj only.
                for kv_name in ("k_proj", "v_proj"):
                    kv_proj = getattr(layer.self_attn, kv_name, None)
                    if kv_proj is not None and kk not in gemma4_kv_shared_layers:
                        get_state_dict(f"{prefix}.{kv_name}", 0, state_dict, kv_proj)
            elif use_fused_qkv:
                # phi3 family keeps qkv fused; splitting causes a size mismatch
                # when activating the adapter.
                # https://github.com/vllm-project/vllm/blob/9b693d023cf595e60b5346fdeeb41cf2a6eda838/vllm/model_executor/models/phi3.py
                get_state_dict(f"{prefix}.qkv_proj", 0, state_dict, qkv_proj, slice_weights=False)
            else:
                get_state_dict(f"{prefix}.q_proj", 0, state_dict, qkv_proj)
                if kk not in gemma4_kv_shared_layers:
                    get_state_dict(f"{prefix}.k_proj", 1, state_dict, qkv_proj)
                if kk not in gemma4_kv_shared_layers:
                    get_state_dict(f"{prefix}.v_proj", 2, state_dict, qkv_proj)
            get_state_dict(f"{prefix}.{o_proj_name}", 0, state_dict, o_proj)
            # MuseGlimmer: vLLM output_gate_proj is HF self_attn.gate_proj (sigmoid gate on the attention output)
            output_gate_proj = getattr(layer.self_attn, "output_gate_proj", None)
            if output_gate_proj is not None:
                get_state_dict(f"{prefix}.gate_proj", 0, state_dict, output_gate_proj)
        elif hasattr(layer, "cross_attn"):
            prefix = f"{vllm_text_model_prefix}.layers.{kk}.cross_attn"
            qkv_proj = layer.cross_attn.qkv_proj
            o_proj = layer.cross_attn.o_proj
            name = re.sub(r"\.(\d+)\.", r"[\1].", prefix.replace('model.language_model','language_model.model', 1) + ".qkv_proj")
            cross_attn_layer = eval(f'vllm_internals.{name}')
            q_proj = cross_attn_layer.proj['q_proj_decoder']
            kv_proj = cross_attn_layer.proj['kv_proj_encoder']
            get_state_dict(f"{prefix}.q_proj", 0, state_dict, q_proj)
            get_state_dict(f"{prefix}.k_proj", 1, state_dict, kv_proj)
            get_state_dict(f"{prefix}.v_proj", 2, state_dict, kv_proj)
            get_state_dict(f"{prefix}.o_proj", 0, state_dict, o_proj)
        elif hasattr(layer, "linear_attn"):
            # Qwen3.5 Gated Delta Net (GDN) linear attention layers
            extract_gdn_layers(
                layer.linear_attn,
                f"{vllm_text_model_prefix}.layers.{kk}.linear_attn",
                state_dict, quant_state_dict, get_state_dict,
            )
        elif hasattr(layer, "short_conv"):
            # LFM2 conv layers: vLLM short_conv is HF conv; in_proj stays fused as in HF
            prefix = f"{vllm_text_model_prefix}.layers.{kk}.conv"
            for name in ("in_proj", "out_proj", "conv"):
                get_state_dict(f"{prefix}.{name}", 0, state_dict, getattr(layer.short_conv, name), slice_weights=False)
        elif hasattr(layer, "mixer"):
            extract_nemotron_h_mixer(
                layer.mixer, f"{vllm_text_model_prefix}.layers.{kk}.mixer",
                state_dict, quant_state_dict, get_state_dict, config = text_config,
            )
        pass

        if is_qwen4_exp:
            extract_qwen4_exp_layer(layer, f"{vllm_text_model_prefix}.layers.{kk}", state_dict, quant_state_dict, get_state_dict)

        if getattr(layer, "per_layer_input_gate", None) is not None:
            get_state_dict(
                f"{vllm_text_model_prefix}.layers.{kk}.per_layer_input_gate",
                0, state_dict, layer.per_layer_input_gate,
            )
        if getattr(layer, "per_layer_projection", None) is not None:
            get_state_dict(
                f"{vllm_text_model_prefix}.layers.{kk}.per_layer_projection",
                0, state_dict, layer.per_layer_projection,
            )

        # Use layernorms from the layer configuration
        layernorm_names = [name.format(kk=kk) for name in layer_config['layernorms']]

        for layernorm_name in layernorm_names:
            if kk in gemma4_kv_shared_layers and ".self_attn.k_norm" in layernorm_name:
                continue
            vllm_name = layernorm_name.replace(f".{kk}.", f"[{kk}].").replace(vllm_text_model_prefix, "vllm_text_model")
            try:
                layernorm = eval(vllm_name).state_dict()["weight"]
                layernorm_name = f"{layernorm_name}.weight"
                state_dict[layernorm_name] = layernorm
                quant_state_dict[layernorm_name] = state_dict[layernorm_name]
            except Exception as e:
                skipped_layernorms.append(layernorm_name.split(".")[-1])
        pass

        if hasattr(layer, "layer_scalar"):
            state_dict[f"{vllm_text_model_prefix}.layers.{kk}.layer_scalar"] = layer.layer_scalar.data
            quant_state_dict[f"{vllm_text_model_prefix}.layers.{kk}.layer_scalar"] = layer.layer_scalar.data

        # LFM2: vLLM fuses HF w1 (gate) + w3 (up) as w13 (w1 in vLLM <= 0.15)
        feed_forward = getattr(layer, "feed_forward", None)
        w13 = getattr(feed_forward, "w13", None) or getattr(feed_forward, "w1", None)
        experts = getattr(feed_forward, "experts", None)
        experts = getattr(experts, "base_layer", experts)  # FusedMoEWithLoRA under enable_lora
        prefix = f"{vllm_text_model_prefix}.layers.{kk}.feed_forward"
        if not hasattr(layer, "mlp") and w13 is not None:
            get_state_dict(f"{prefix}.w1", 0, state_dict, w13)
            get_state_dict(f"{prefix}.w3", 1, state_dict, w13)
            get_state_dict(f"{prefix}.w2", 0, state_dict, feed_forward.w2)
        elif not hasattr(layer, "mlp") and hasattr(getattr(experts, "routed_experts", experts), "w13_weight"):
            # LFM2-MoE: FusedMoE w13 [E, 2I, H] / w2 [E, H, I] = HF gate_up_proj / down_proj (vLLM >= 0.24: on routed_experts)
            found = vllm_moe_expert_descriptor(experts, f"layer {kk}", text_config)
            moe_tensors = {
                f"{prefix}.experts.gate_up_proj": found["w13"],
                f"{prefix}.experts.down_proj": found["w2"],
                f"{prefix}.gate.weight": feed_forward.gate.weight,
            }
            expert_bias = getattr(feed_forward.gate, "e_score_correction_bias", None)
            if expert_bias is not None:
                moe_tensors[f"{prefix}.expert_bias"] = expert_bias
            fp8_keys = set()
            if found["scheme"] == "fp8_block":
                for key, name in (("w13", "gate_up_proj"), ("w2", "down_proj")):
                    fp8_keys.add(f"{prefix}.experts.{name}")
                    moe_tensors[f"{prefix}.experts.{name}_scale_inv"] = found[f"{key}_scale_inv"]
            for key, value in moe_tensors.items():
                # float8 also passes is_floating_point(); only the descriptor's FP8 experts are allowed
                if key not in fp8_keys and value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                    raise NotImplementedError(
                        f"Unsloth: fast_inference cannot rebuild quantized MoE weights ({key}); "
                        "load the model in 16-bit or set fast_inference = False."
                    )
                state_dict[key] = value.data
                quant_state_dict[key] = value.data
        elif not hasattr(layer, "mlp") and feed_forward is not None:
            raise NotImplementedError(
                f"Unsloth: fast_inference cannot rebuild layer {kk}'s {type(feed_forward).__name__} from vLLM; "
                "set fast_inference = False."
            )

        # Gemma-4 MoE runs beside the dense MLP (no .mlp. in HF names); vLLM 0.31 drops layer.moe.
        moe_block = getattr(layer, "moe", None)
        if moe_block is None and hasattr(layer, "experts") and hasattr(layer, "router"):
            moe_block = layer
        if moe_block is not None and hasattr(moe_block, "experts"):
            extract_moe_layers(
                moe_block, f"{vllm_text_model_prefix}.layers.{kk}",
                state_dict, quant_state_dict, get_state_dict,
                router = getattr(layer, "router", None), config = text_config,
            )

        # PhiMoE, MiniMax-M2 and GraniteMoE also use block_sparse_moe in vLLM, so keep the model_type check.
        block_sparse_moe = getattr(layer, "block_sparse_moe", None)
        if getattr(text_config, "model_type", None) == "mixtral" and \
            not hasattr(layer, "mlp") and hasattr(block_sparse_moe, "experts"):
            hf_name = "mlp" if Version("transformers") >= Version("5.0.0") else "block_sparse_moe"
            extract_moe_layers(
                block_sparse_moe, f"{vllm_text_model_prefix}.layers.{kk}.{hf_name}",
                state_dict, quant_state_dict, get_state_dict, config = text_config,
            )
            continue

        if not hasattr(layer, "mlp"):
            continue

        mlp_prefix = f"{vllm_text_model_prefix}.layers.{kk}.mlp"
        if not hasattr(layer.mlp, "gate_up_proj") and hasattr(layer.mlp, "experts"):
            extract_moe_layers(
                layer.mlp, mlp_prefix, state_dict, quant_state_dict, get_state_dict,
                config = text_config,
            )
            continue

        proj = getattr(layer.mlp, "gate_up_proj", None)
        use_fused_gate_up = _is_fused_module("gate_up_proj")
        if proj is None:
            # Transformers backend: GLU fuser cannot fuse a compiled MLP, so gate / up stay separate.
            get_state_dict(f"{vllm_text_model_prefix}.layers.{kk}.mlp.gate_proj", 0, state_dict, layer.mlp.gate_proj)
            get_state_dict(f"{vllm_text_model_prefix}.layers.{kk}.mlp.up_proj",   0, state_dict, layer.mlp.up_proj)
        elif use_fused_gate_up:
            # phi3 family keeps gate_up_proj fused; splitting breaks the adapter.
            # https://github.com/vllm-project/vllm/blob/9b693d023cf595e60b5346fdeeb41cf2a6eda838/vllm/model_executor/models/phi3.py
            get_state_dict(f"{vllm_text_model_prefix}.layers.{kk}.mlp.gate_up_proj", 0, state_dict, proj, slice_weights=False)
        else:
            get_state_dict(f"{vllm_text_model_prefix}.layers.{kk}.mlp.gate_proj", 0, state_dict, proj)
            get_state_dict(f"{vllm_text_model_prefix}.layers.{kk}.mlp.up_proj",   1, state_dict, proj)

        proj = layer.mlp.down_proj
        get_state_dict(f"{vllm_text_model_prefix}.layers.{kk}.mlp.down_proj", 0, state_dict, proj)
    pass

    if len(skipped_layernorms) != 0:
        print(f"Unsloth: Just some info: will skip parsing {list(set(skipped_layernorms))}")
    pass

    if is_vision_model:
        extract_vision_layers(vllm_internals, state_dict, quant_state_dict, get_state_dict)
    # Final norm: model.norm, model.embedding_norm on LFM2, model.norm_f on Nemotron-H
    if is_qwen4_exp:
        # No final RMSNorm: the hyper-connection mixer folds the residual streams
        extract_qwen4_exp_model(vllm_text_model, vllm_text_model_prefix, state_dict, quant_state_dict, get_state_dict)
    else:
        norm_name = next(x for x in ("norm", "embedding_norm", "norm_f") if hasattr(vllm_text_model, x))
        norm_prefix = f"{vllm_text_model_prefix}.{norm_name}.weight"
        state_dict[norm_prefix] = getattr(vllm_text_model, norm_name).weight.data
        quant_state_dict[norm_prefix] = state_dict[norm_prefix]

    # Gemma4 top-level per-layer-input modules
    for extra_name in ("embed_tokens_per_layer", "per_layer_model_projection", "per_layer_projection_norm"):
        component = getattr(vllm_text_model, extra_name, None)
        if component is None:
            continue
        prefix = f"{vllm_text_model_prefix}.{extra_name}"
        if hasattr(component, "weight"):
            get_state_dict(prefix, 0, state_dict, component, slice_weights=False)
        else:
            for param_name, param in component.named_parameters():
                key = f"{prefix}.{param_name}"
                state_dict[key] = param.data
                quant_state_dict[key] = param.data

    # LM Head
    if not getattr(text_config, "tie_word_embeddings", False):
        lm_layer = next((mod for name, mod in vllm_internals.named_modules() if name == "lm_head" or name.endswith(".lm_head")), None)
        if lm_layer is None:
            raise RuntimeError("Unsloth: could not find lm_head in vLLM internals")
        get_state_dict("lm_head", 0, state_dict, lm_layer, slice_weights=False)
    else:
        # Fallback to embed_tokens for tied embeddings
        embed_key = f"{vllm_text_model_prefix}.{embed_name}.weight"
        if embed_key in state_dict:
            lm_weight = state_dict[embed_key]
            state_dict["lm_head.weight"] = lm_weight
            quant_state_dict["lm_head.weight"] = lm_weight

    model_config = getattr(llm_engine, "model_config", None)
    load_config = getattr(getattr(llm_engine, "vllm_config", None), "load_config", None)
    checkpoint_source = (
        getattr(model_config, "model", None) or getattr(config, "_name_or_path", None),
        getattr(model_config, "revision", None),
        getattr(load_config, "download_dir", None),
    )
    verify_vllm_moe_experts_match_checkpoint(
        quant_state_dict,
        checkpoint_source[0],
        revision = checkpoint_source[1],
        cache_dir = checkpoint_source[2],
    )
    # Attribute, not key: consumers iterate tensors; on the HF config it would hit config.json.
    quant_state_dict._unsloth_checkpoint_source = checkpoint_source

    if not return_state_dict: state_dict = None
    return state_dict, quant_state_dict
pass


# lm_head is tied to the embeddings, so it may legitimately be absent from either side
TIED_LM_HEAD_KEYS = frozenset((
    "lm_head.weight",
    "model.lm_head.weight",
    "model.language_model.lm_head.weight",
    "model.text_model.lm_head.weight",
))
TIED_EMBED_KEYS = (
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "model.text_model.embed_tokens.weight",
)


@torch.inference_mode
def assert_same_state_dict(old_state_dict, new_state_dict):
    # All Unsloth Zoo code licensed under LGPLv3
    # args: hf, vllm

    def _normalize_state_dict_tensor(value):
        if isinstance(value, torch.nn.Parameter):
            value = value.detach()
        if not isinstance(value, torch.Tensor):
            return None
        if value.is_sparse:
            value = value.to_dense()
        return value.contiguous()

    difference = new_state_dict.keys() ^ old_state_dict.keys()
    difference -= TIED_LM_HEAD_KEYS
    if len(difference) != 0:
        missing_from_hf = new_state_dict.keys() - old_state_dict.keys()
        missing_from_vllm = old_state_dict.keys() - new_state_dict.keys()
        print(f'Unsloth: Failed comparing state_dict with Missing from hf: {missing_from_hf}\nMissing from vllm: {missing_from_vllm}')
        raise RuntimeError(f"Unsloth: Failed comparing state_dict with {difference}")
    pass

    failures = {}

    for key in old_state_dict:
        try:
            old_val = _normalize_state_dict_tensor(old_state_dict[key])
            new_val = _normalize_state_dict_tensor(new_state_dict[key])
            if old_val is None or new_val is None:
                continue
            loose_tol = old_val.dtype != new_val.dtype or (new_val.element_size() < 2)
            if loose_tol:
                # Compare in fp32: vLLM stores FP8 weight scale in fp32, HF in 16bit
                old_val = old_val.to(torch.float32)
                new_val = new_val.to(torch.float32)
                torch.testing.assert_close(old_val, new_val, check_stride = False, atol = 1e-4, rtol = 1e-3)
            else:
                torch.testing.assert_close(old_val, new_val, check_stride = False)
        except Exception as error:
            if key in TIED_LM_HEAD_KEYS:
                # excused above: compare against the embedding it is tied to
                key1 = next((k for k in (key,) + TIED_EMBED_KEYS if k in old_state_dict), None)
                key2 = next((k for k in (key,) + TIED_EMBED_KEYS if k in new_state_dict), None)

                if key1 is not None and key2 is not None:
                    try:
                        torch.testing.assert_close(
                            _normalize_state_dict_tensor(old_state_dict[key1]),
                            _normalize_state_dict_tensor(new_state_dict[key2]),
                            check_stride = False,
                            atol = 1e-4,
                            rtol = 1e-3,
                        )
                    except Exception:
                        failures[key] = error
                else:
                    failures[key] = error
            else:
                failures[key] = error
        pass

    # The loop above walks old_state_dict, so a new-only tied head met no comparison.
    for key in sorted(TIED_LM_HEAD_KEYS & (new_state_dict.keys() - old_state_dict.keys())):
        ref = next((k for k in (key.replace("lm_head", "embed_tokens"),) + TIED_EMBED_KEYS
                    if k in old_state_dict), None)
        if ref is None: continue
        old_val = _normalize_state_dict_tensor(old_state_dict[ref])
        new_val = _normalize_state_dict_tensor(new_state_dict[key])
        if old_val is None or new_val is None: continue
        try:
            torch.testing.assert_close(
                old_val.to(torch.float32), new_val.to(torch.float32),
                check_stride = False, atol = 1e-4, rtol = 1e-3,
            )
        except Exception as error:
            failures[key] = error
    pass

    if len(failures) > 0:
        error_message = "\n".join([f"[{key}]\n{str(error)}" for key, error in failures.items()])
        raise RuntimeError(f"Unsloth: Failed comparing state_dict with {len(failures)}: {error_message}")
pass

def _align_mla_softmax_scale(model, config):
    """Set HF DeepSeek attention to vLLM's YaRN softmax scale qk_head_dim ** -0.5 * mscale(mscale_all_dim) ** 2
    (DeepSeek's reference too); transformers < 5 DeepseekV2Attention drops the mscale ** 2. Returns modules changed."""
    # All Unsloth Zoo code licensed under LGPLv3
    text_config = getattr(config, "text_config", None) or config
    if getattr(text_config, "model_type", None) not in ("deepseek_v2", "deepseek_v3"): return 0
    rope = getattr(text_config, "rope_parameters", None) or getattr(text_config, "rope_scaling", None) or {}
    if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type")) != "yarn": return 0
    mscale_all_dim = float(rope.get("mscale_all_dim", 0) or 0)
    factor = float(rope.get("factor", 1) or 1)
    mscale = 0.1 * mscale_all_dim * math.log(factor) + 1.0 if factor > 1 else 1.0
    head_dim = getattr(text_config, "qk_nope_head_dim", 0) + getattr(text_config, "qk_rope_head_dim", 0)
    if not head_dim: return 0
    want = head_dim ** -0.5 * mscale * mscale
    changed = 0
    for module in model.modules():
        scaling = getattr(module, "scaling", None)
        if hasattr(module, "kv_b_proj") and isinstance(scaling, float) and not math.isclose(scaling, want, rel_tol = 1e-6):
            module.scaling = want
            changed += 1
    if changed:
        logger.info(
            f"Unsloth: set the softmax scale of {changed} DeepSeek attention layers to vLLM's YaRN scale {want:.6g}."
        )
    return changed
pass


def _set_per_expert_linears(experts, attr_name, weight, where):
    """Alias each expert's rows of vLLM's stacked w13 [E, 2I, H] / w2 [E, H, I] onto a ModuleList of HF gated MLPs."""
    # All Unsloth Zoo code licensed under LGPLv3
    names = ("gate_proj", "up_proj", "down_proj")
    if len(experts) and all(hasattr(e, "w1") and hasattr(e, "w2") and hasattr(e, "w3") for e in experts):
        names = ("w1", "w3", "w2")
    if weight.dim() != 3 or weight.shape[0] != len(experts) or \
        not all(all(hasattr(e, name) for name in names) for e in experts):
        raise NotImplementedError(
            f"Unsloth: fast_inference cannot map vLLM's stacked experts {where} {tuple(weight.shape)} onto "
            f"{len(experts)} {type(experts[0]).__name__ if len(experts) else 'missing'} experts; "
            "set fast_inference = False."
        )
    for e, expert in enumerate(experts):
        if attr_name == "gate_up_proj":
            inter = weight.shape[1] // 2
            parts = ((names[0], weight[e, :inter]), (names[1], weight[e, inter:]))
        else:
            parts = ((names[2], weight[e]),)
        for name, w in parts:
            layer = torch.nn.Linear(0, 0, bias = False, device = w.device)
            layer.out_features, layer.in_features = w.shape
            layer.weight = torch.nn.Parameter(w, requires_grad = False)
            setattr(expert, name, layer)
pass


def _refresh_placeholder_dims(parent, attr_name, weight):
    # All Unsloth Zoo code licensed under LGPLv3
    if attr_name != "weight" or weight.ndim != 2: return
    if isinstance(parent, torch.nn.Linear):
        parent.out_features, parent.in_features = weight.shape
    elif isinstance(getattr(parent, "hidden_dim", None), int) and isinstance(getattr(parent, "num_experts", None), int):
        parent.num_experts, parent.hidden_dim = weight.shape
pass


GEMMA4_AUDIO_PREFIXES = ("model.audio_tower.", "model.embed_audio.")
# Quantization state saved beside a packed weight (bitsandbytes, fp8, GPTQ / AWQ).
_QUANT_STATE_SUFFIXES = (
    "absmax", "quant_map", "nested_absmax", "nested_quant_map", "SCB", "weight_format",
    "weight_scale", "weight_scale_inv", "input_scale", "scales", "qweight", "qzeros", "g_idx",
)
_FLOAT_SAFETENSORS_DTYPES = ("F16", "BF16", "F32", "F64")


def _drop_gemma4_audio(new_model, reason):
    inner = getattr(new_model, "model", new_model)
    for name in ("audio_tower", "embed_audio"):
        if getattr(inner, name, None) is not None: setattr(inner, name, None)
    logger.warning(
        f"Unsloth: {reason}, so the Gemma-4 audio tower was dropped from the training model. "
        "Audio inputs need fast_inference = False."
    )
    return 0
pass


def _gemma4_audio_missing_reason(new_model, keys):
    # Incomplete checkpoint = random-init leftovers; aliased tensors need only one name.
    present = set(keys)
    groups = {}
    for name, param in new_model.named_parameters(remove_duplicate = False):
        if name.startswith(GEMMA4_AUDIO_PREFIXES): groups.setdefault(id(param), []).append(name)
    for module_name, module in new_model.named_modules(remove_duplicate = False):
        skip = getattr(module, "_non_persistent_buffers_set", set())
        for buffer_name, buffer in module._buffers.items():
            if buffer is None or buffer_name in skip: continue
            name = f"{module_name}.{buffer_name}" if module_name else buffer_name
            if name.startswith(GEMMA4_AUDIO_PREFIXES): groups.setdefault(id(buffer), []).append(name)
    missing = sorted(names[0] for names in groups.values() if not any(n in present for n in names))
    if len(missing) == 0: return None
    shown = ", ".join(missing[:3]) + (f" and {len(missing) - 3} more" if len(missing) > 3 else "")
    return f"the checkpoint has no audio tensor for {shown}"
pass


def _gemma4_audio_quantized_reason(keys, weight_map, installable):
    # Quantized tower would lose its quant state when cast, so install nothing.
    for key in keys:
        last = key.rsplit(".", 1)[-1]
        if last in _QUANT_STATE_SUFFIXES or "quant_state" in key:
            return f"the checkpoint stores the audio tower quantized ({key})"
    from safetensors import safe_open
    by_file = {}
    for key in keys:
        if key in installable: by_file.setdefault(weight_map[key], []).append(key)
    for file, file_keys in by_file.items():
        with safe_open(file, framework = "pt") as f:
            for key in file_keys:
                sl = f.get_slice(key)
                dtype, shape = sl.get_dtype(), tuple(sl.get_shape())
                if dtype not in _FLOAT_SAFETENSORS_DTYPES:
                    return f"the checkpoint stores {key} as {dtype}, not a 16 / 32-bit float"
                # Placeholder dims are 1-wide; every other dim must match the model.
                expected = tuple(installable[key].shape)
                if len(shape) != len(expected) or any(
                    e != 1 and e != g for e, g in zip(expected, shape)
                ):
                    return f"the checkpoint shape {shape} of {key} does not match {expected}"
    return None
pass


def _load_gemma4_audio_from_checkpoint(new_model, config, weight_map = None, checkpoint_source = None):
    # vLLM never builds the audio tower, so load it from the checkpoint (returns tensors loaded); checkpoint_source is
    # vLLM's (path, revision, cache_dir), else the config's commit hash pins the snapshot.
    if getattr(config, "audio_config", None) is None: return 0
    if weight_map is None:
        if checkpoint_source is not None and checkpoint_source[0] is not None:
            model_path, revision, cache_dir = checkpoint_source
        else:
            model_path = getattr(config, "model_name", None) or getattr(config, "_name_or_path", None)
            revision, cache_dir = getattr(config, "_commit_hash", None), None
        try:
            weight_map = _resolve_safetensors_index(model_path, revision, cache_dir)
        except Exception:
            weight_map = None
    keys = [k for k in (weight_map or {}) if k.startswith(GEMMA4_AUDIO_PREFIXES)]
    if len(keys) == 0:
        return _drop_gemma4_audio(new_model, "could not read the audio tower from the checkpoint")
    from safetensors import safe_open
    params = dict(new_model.named_parameters(remove_duplicate = False))
    buffers = dict(new_model.named_buffers(remove_duplicate = False))
    installable = {k: params.get(k, buffers.get(k)) for k in keys}
    installable = {k: v for k, v in installable.items() if v is not None}
    reason = _gemma4_audio_missing_reason(new_model, keys) or \
        _gemma4_audio_quantized_reason(keys, weight_map, installable)
    if reason is not None:
        return _drop_gemma4_audio(new_model, reason)
    by_file = {}
    for key in keys: by_file.setdefault(weight_map[key], []).append(key)
    loaded = 0
    from .safetensors_pread import pread_backend_kwargs
    for file, file_keys in by_file.items():
        # each tensor is copied once to the model's device: pread where mmap -> GPU is slow
        with safe_open(file, framework = "pt", device = "cpu", **pread_backend_kwargs()) as f:
            for key in file_keys:
                old = params.get(key, buffers.get(key))
                if old is None: continue
                value = f.get_tensor(key).to(device = old.device, dtype = old.dtype)
                parent_name, _, attr_name = key.rpartition(".")
                parent = new_model.get_submodule(parent_name)
                if key in params:
                    parent._parameters[attr_name] = torch.nn.Parameter(value, requires_grad = False)
                    _refresh_placeholder_dims(parent, attr_name, value)
                else:
                    parent._buffers[attr_name] = value
                loaded += 1
    return loaded
pass


def _accepted_kwargs(cls, kwargs):
    """Drop kwargs `cls.__init__` rejects (FP8Linear lost `dtype` in 5.10; Fbgemm `weight_dtype` -> `dtype` in 5.0)."""
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()): return kwargs
    return {k: v for k, v in kwargs.items() if k in params}
pass


def _fp8_experts_class():
    """transformers' FP8Experts routed through its experts interface (as `replace_with_fp8_linear` builds it)."""
    try:
        from transformers.integrations.finegrained_fp8 import FP8Experts, ALL_FP8_EXPERTS_FUNCTIONS
        from transformers.integrations.moe import use_experts_implementation
    except Exception:
        return None
    return functools.partial(
        _build_fp8_experts, FP8Experts, ALL_FP8_EXPERTS_FUNCTIONS, use_experts_implementation,
    )
pass


def _build_fp8_experts(FP8Experts, interface, use_experts_implementation, config, block_size):
    kwargs = dict(has_bias = False, has_gate = True)
    try:
        cls = use_experts_implementation(experts_class = FP8Experts, experts_interface = interface, **kwargs)
    except TypeError:
        cls = use_experts_implementation(experts_class = FP8Experts, experts_interface = interface)
    with torch.device("meta"):
        return cls(**_accepted_kwargs(FP8Experts, dict(
            config = config, block_size = tuple(block_size), activation_scheme = "dynamic",
            scale_fmt = "float", **kwargs,
        )))
pass


def _swap_in_fp8_experts(new_model, quant_state_dict, config):
    """Replace each HF experts module whose vLLM experts are block FP8 by a meta FP8Experts.

    The binding loop then points gate_up_proj / down_proj and their *_scale_inv at vLLM's tensors,
    so nothing is allocated and no float8 tensor is ever cast.
    """
    suffix = ".gate_up_proj_scale_inv"
    names = [k for k in quant_state_dict if k.endswith(".experts" + suffix)]
    if not names: return
    build = _fp8_experts_class()
    if build is None:
        raise NotImplementedError(
            "Unsloth: fast_inference with block FP8 MoE experts needs transformers' FP8Experts "
            "(transformers >= 5), which this transformers does not have. Upgrade transformers, load the "
            "16-bit (BF16) checkpoint, or set fast_inference = False."
        )
    text_config = getattr(config, "text_config", None) or config
    step3p7_limits = []
    for name in names:
        path = name[: -len(suffix)].replace("language_model.model", "language_model")
        old = new_model.get_submodule(path)
        experts_config = getattr(old, "config", None) or text_config
        if getattr(old, "act_fn", None) is torch.nn.functional.silu and getattr(experts_config, "hidden_act", None) is None \
            and getattr(experts_config, "hidden_activation", None) is None:
            # LFM2-MoE hard-codes F.silu and names no activation, which FP8Experts reads.
            experts_config = copy.copy(experts_config)
            experts_config.hidden_act = "silu"
        new = build(experts_config, list(FP8_MOE_SHARED_BLOCK))
        new.requires_grad_(False)
        new._unsloth_vllm_shared_fp8 = True
        new_model.set_submodule(path, new)
        if type(old).__name__ == "Step3p7Experts":
            step3p7_limits.append((new_model.get_submodule(path.rpartition(".")[0]), getattr(old, "limit", None)))
    if step3p7_limits:
        from unsloth_zoo.temporary_patches.step3p7_moe import _adopt_step3p7_fp8_experts
        _adopt_step3p7_fp8_experts(new_model, step3p7_limits)
pass


def _native_config_for_vllm_rebuild(config):
    """Native config for a trust_remote_code Nemotron-H: vLLM uses native names, and from_config on the remote config fails on its block names ("mamba")."""
    if getattr(config, "model_type", None) != "nemotron_h": return config
    if not str(type(config).__module__).startswith("transformers_modules"): return config
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        native_class = CONFIG_MAPPING["nemotron_h"]
    except Exception:
        return config
    kwargs = {k: v for k, v in config.to_dict().items() if k not in ("auto_map", "model_type", "layers_block_type")}
    native = native_class(**kwargs)
    for attr in ("_name_or_path", "model_name"):
        if hasattr(config, attr): setattr(native, attr, getattr(config, attr))
    return native
pass


# Embeddings stored under another name: Nemotron-H keeps `embeddings` (see get_vllm_state_dict).
_EXTRA_EMBED_KEYS = ("model.embeddings.weight",)


def _shared_weight_dtype(quant_state_dict, dtype):
    """The dtype to build the Hugging Face side in. On XPU the loader and vLLM can judge bf16 on different
    devices (vLLM refuses bf16 on an Arc A770; a released unsloth judges an unused emulating XPU), so
    follow the fp16 / bf16 embedding vLLM shares in either direction, never a guess.
    Elsewhere only the fp16 fallback is followed: FORCE_FLOAT32 families ask for bf16 on a T4 too, and a
    bf16 rebuild would copy every shared weight."""
    if dtype not in (torch.float16, torch.bfloat16):
        return dtype
    if DEVICE_TYPE != "xpu" and dtype != torch.bfloat16:
        return dtype
    for key in TIED_EMBED_KEYS + _EXTRA_EMBED_KEYS:
        weight = getattr(quant_state_dict.get(key, None), "data", quant_state_dict.get(key, None))
        if isinstance(weight, torch.Tensor):
            if DEVICE_TYPE != "xpu":
                return torch.float16 if weight.dtype == torch.float16 else dtype
            return weight.dtype if weight.dtype in (torch.float16, torch.bfloat16) else dtype
    return dtype
pass


def _normal_tensors_after_rebuild(new_model, quant_state_dict):
    """convert_vllm_to_huggingface runs under inference_mode, so tensors it creates (casts like the float32 GDN
    A_log, rotary buffers) are inference tensors autograd cannot save for backward. Clone them; vLLM-shared
    storage is left alone."""
    shared = set()
    for value in quant_state_dict.values():
        value = getattr(value, "data", value)
        # vLLM's weights are normal tensors; one the extraction built (BnB dequantize, torch.cat) is not shared.
        if isinstance(value, torch.Tensor) and not value.is_inference():
            try: shared.add(value.untyped_storage().data_ptr())
            except Exception: pass
    replaced = {}  # id -> (original, clone): tied tensors stay tied; holding the original keeps ids unique
    with torch.inference_mode(False):
        for module in new_model.modules():
            for name, param in list(module._parameters.items()):
                # Plain Parameters only: a Params4bit / FP8 subclass carries state a clone would drop.
                if type(param) is not torch.nn.Parameter or not param.is_inference(): continue
                if param.untyped_storage().data_ptr() in shared: continue
                if id(param) not in replaced:
                    new = torch.nn.Parameter(param.data.clone(), requires_grad = param.requires_grad)
                    # Keep attributes set on the Parameter itself (FP8 weight.input_scale_ub).
                    new.__dict__.update(param.__dict__)
                    replaced[id(param)] = (param, new)
                module._parameters[name] = replaced[id(param)][1]
            for name, buffer in list(module._buffers.items()):
                if buffer is None or not buffer.is_inference(): continue
                if buffer.untyped_storage().data_ptr() in shared: continue
                if id(buffer) not in replaced: replaced[id(buffer)] = (buffer, buffer.clone())
                module._buffers[name] = replaced[id(buffer)][1]
    return new_model
pass


@torch.inference_mode
def convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.float16, bnb_config = None, is_vision_model = False):
    # All Unsloth Zoo code licensed under LGPLv3
    # Unmerges vLLM modules into an HF-compatible model
    def _unwrap_tensor(value):
        return getattr(value, "data", value)

    dtype = _shared_weight_dtype(quant_state_dict, dtype)
    if is_deepseek_v41_config(config):
        return _normal_tensors_after_rebuild(
            convert_deepseek_v41_vllm_to_huggingface(quant_state_dict, config, dtype), quant_state_dict,
        )
    if is_inkling2_config(config):
        return _normal_tensors_after_rebuild(
            convert_inkling2_vllm_to_huggingface(quant_state_dict, config, dtype, is_vision_model = is_vision_model),
            quant_state_dict,
        )
    config = _native_config_for_vllm_rebuild(config)
    set_dtype_in_config(config, dtype)
    for subconfig_name in ("text_config", "vision_config", "audio_config"):
        subconfig = getattr(config, subconfig_name, None)
        if subconfig is not None:
            set_dtype_in_config(subconfig, dtype)
    new_model, original_meta_model, layer_count, layer_names = create_empty_model(config, dtype, is_vision_model)
    new_model = new_model.to(device = get_target_device(), dtype = dtype)
    flattened_vision_towers = []
    if is_vision_model:
        # vLLM names SigLIP weights tower.vision_model.*; transformers 5 flattened that tower.
        quant_state_dict, layer_names, flattened_vision_towers = align_vision_tower_names(
            new_model, quant_state_dict, layer_names,
        )
    quantization_config = _quantization_config_as_dict(getattr(config, "quantization_config", {}))
    quant_method = get_quant_type(config)
    kwargs = dict()
    row_fp8_config = False
    compute_dtype = dtype  # Do not use config file's dtype!
    _swap_in_fp8_experts(new_model, quant_state_dict, config)

    if quantization_config != {} or bnb_config is not None:
        # Get quantization_config flags
        if quantization_config != {}:
            if quant_method == 'bitsandbytes':
                kwargs["compress_statistics"] = quantization_config["bnb_4bit_use_double_quant"]
                kwargs["quant_type"] = quantization_config["bnb_4bit_quant_type"]
                kwargs["quant_storage"] = _get_dtype(quantization_config["bnb_4bit_quant_storage"])
            elif quant_method == 'fp8':
                kwargs['activation_scheme'] = quantization_config.get('activation_scheme', 'dynamic')
                kwargs['block_size'] = quantization_config.get('weight_block_size')
                # No block size: per-tensor FP8, rebuilt with the row kernels.
                row_fp8_config = not kwargs['block_size']
                try:
                    from transformers.integrations.finegrained_fp8 import FP8Linear # This has patched forward pass for LoRA and training support. Patched in unsloth/kernels/fp8.py
                except:
                    raise ImportError("Unsloth: FP8 models need importing FP8Linear from `transformers.integrations.finegrained_fp8` but we don't see it.")
            elif quant_method == 'fbgemm_fp8':
                kwargs['input_scale_ub'] = torch.tensor([quantization_config['activation_scale_ub']], device = get_target_device())
                row_fp8_config = True
                try:
                    from transformers.integrations.fbgemm_fp8 import FbgemmFp8Linear # This has patched forward pass for LoRA and training support
                except:
                    raise ImportError("Unsloth: FP8 models need importing FbgemmFP8Linear from `transformers.integrations.fbgemm_fp8` but we don't see it.")
            elif quant_method == 'compressed-tensors':
                kwargs['activation_scheme'] = 'dynamic' # mark it dynamic for now
                block_size = [128, 128] # The default we override if we find in config
                config_groups = quantization_config.get('config_groups', None)
                weight_groups = [
                    group['weights'] for group in (config_groups or {}).values()
                    if isinstance(group, dict) and isinstance(group.get('weights'), dict)
                ]
                for weights in weight_groups:
                    block_structure = weights.get('block_structure')
                    if isinstance(block_structure, (list, tuple)) and len(block_structure) == 2:
                        block_size = [int(block_structure[0]), int(block_structure[1])]
                        break
                kwargs['block_size'] = block_size
                # Per-channel and per-tensor scales are one per row after _get_vllm_state_dict.
                row_fp8_config = any(weights.get('strategy') in ('channel', 'tensor') for weights in weight_groups)
                try:
                    from transformers.integrations.finegrained_fp8 import FP8Linear # This has patched forward pass for LoRA and training support. Patched in unsloth/kernels/fp8.py
                except:
                    raise ImportError("Unsloth: FP8 models need importing FP8Linear from `transformers.integrations.finegrained_fp8` but we don't see it.")
        # Get bnb_config flags
        elif bnb_config is not None:
            kwargs["compress_statistics"] = bnb_config.bnb_4bit_use_double_quant
            kwargs["quant_type"] = bnb_config.bnb_4bit_quant_type
            kwargs["quant_storage"] = _get_dtype(bnb_config.bnb_4bit_quant_storage)

    pass
    from torch.nn.modules import Linear

    layernorm_names = [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "q_norm",
        "k_norm",
        # Vision / multimodal norms
        "layer_norm1",       # Gemma-3 vision encoder
        "layer_norm2",       # Gemma-3 vision encoder
        "post_layernorm",    # Gemma-3 vision encoder per-layer norm
        "mm_soft_emb_norm",  # Gemma-3 multimodal projector norm,
        "norm1",              # Qwen2.5-VL vision encoder
        "norm2",              # Qwen2.5-VL vision encoder
        "norm",
    ]
    # Override .to("cuda") to disable it otherwise we'll get
    # ValueError: Blockwise quantization only supports 16/32-bit floats, but got torch.uint8
    def _override_to(self, *args, **kwargs):
        try: return self.to(*args, **kwargs)
        except: return self
    pass

    skipped_layernorms = []
    loaded_buffers = []
    nvfp4_scheme, nvfp4_layers = None, 0
    for kk in range(layer_count):
        for layer_name in layer_names:
            layer_name = layer_name.format(kk = kk)

            if 'language_model.model' in layer_name:
                # vLLM uses language_model.model.layers; HF uses language_model.layers
                layer_name = layer_name.replace('language_model.model', 'language_model')

            is_weight = True
            if layer_name in quant_state_dict:
                # nn.Parameter attributes have no .weight
                weight = quant_state_dict[layer_name]
                is_weight = False
            else:
                if f"{layer_name}.weight" not in quant_state_dict:
                    if f"{layer_name}.weight_packed" in quant_state_dict:
                        if nvfp4_scheme is None:
                            nvfp4_scheme = _nvfp4_ct_scheme(config)
                        _set_nvfp4_ct_linear(new_model, layer_name, quant_state_dict, nvfp4_scheme)
                        nvfp4_layers += 1
                        continue
                    if "norm" in layer_name:
                        skipped_layernorms.append(layer_name.split(".")[-1])
                    continue
                pass
                weight = quant_state_dict[f"{layer_name}.weight"]

            if f"{layer_name}.bias" in quant_state_dict:
                has_bias = True
                bias_layout = vllm_tp_layout(quant_state_dict[f"{layer_name}.bias"])
                bias = _unwrap_tensor(quant_state_dict[f"{layer_name}.bias"])
                bias = torch.nn.Parameter(bias, requires_grad = False)
                if bias_layout is not None: bias._unsloth_vllm_tp = bias_layout
            else:
                has_bias = False
                bias = None
            pass

            fp8_weight_scale = None
            if f"{layer_name}.weight_scale" in quant_state_dict:
                fp8_weight_scale = quant_state_dict[f"{layer_name}.weight_scale"]
            elif f"{layer_name}.weight_scale_inv" in quant_state_dict:
                fp8_weight_scale = quant_state_dict[f"{layer_name}.weight_scale_inv"]
            pass

            if fp8_weight_scale is not None: assert fp8_weight_scale.ndim in [1,2], f"we only support row quantized (ndim=1) and block quantized(ndim=2) fp8 but found {fp8_weight_scale.ndim}"

            if layer_name in quant_state_dict:
                # nn.Parameter attributes have no .weight
                layer_name_br = re.sub(r"\.([\d]+)(?=\.|$)", lambda x: f"[{x.group(1)}]", layer_name)
                raw_value = _unwrap_tensor(weight)
                parent_path, _, attr_name = layer_name_br.rpartition(".")
                parent = eval(f"new_model.{parent_path}") if parent_path else new_model
                if isinstance(parent, torch.nn.ModuleList) and attr_name in ("gate_up_proj", "down_proj"):
                    # transformers < 5 keeps the experts as a ModuleList of gated MLPs
                    _set_per_expert_linears(parent, attr_name, raw_value, layer_name)
                    continue
                if attr_name in getattr(parent, "_buffers", {}):
                    parent._buffers[attr_name] = raw_value
                    loaded_buffers.append((parent, attr_name, raw_value))
                else:
                    layer = torch.nn.Parameter(raw_value, requires_grad = False)
                    exec(f"new_model.{layer_name_br} = layer")
                    _refresh_placeholder_dims(parent, attr_name, raw_value)
                continue
            elif fp8_weight_scale is not None:
                if quant_method not in ("fp8", "fbgemm_fp8", "compressed-tensors"):
                    # load_in_fp8 has no quantization_config: [N, 1] scale = fp8_per_channel, 2D grid = fp8_per_block.
                    from transformers.integrations.finegrained_fp8 import FP8Linear
                    from transformers.integrations.fbgemm_fp8 import FbgemmFp8Linear
                    kwargs.setdefault("input_scale_ub", None)
                    kwargs.setdefault("activation_scheme", "dynamic")
                    kwargs.setdefault("block_size", [128, 128])
                    # Keep the [N, 1] shape: Unsloth's row kernels (weight_dequant, fp8_linear) key on it.
                    online_row_fp8 = fp8_weight_scale.ndim == 2 and fp8_weight_scale.shape[1] == 1
                elif row_fp8_config and fp8_weight_scale.ndim == 2 and fp8_weight_scale.shape[1] == 1:
                    from transformers.integrations.fbgemm_fp8 import FbgemmFp8Linear
                    kwargs.setdefault("input_scale_ub", None)
                    online_row_fp8 = True
                else:
                    online_row_fp8 = False
                if fp8_weight_scale.ndim == 1 or online_row_fp8:
                    # FP8 dynamic/static (not block) quant
                    fbgemm_kwargs = dict(in_features = 0, out_features = 0, bias = has_bias, weight_dtype = dtype, dtype = dtype)
                    layer = FbgemmFp8Linear(**_accepted_kwargs(FbgemmFp8Linear, fbgemm_kwargs)).to(get_target_device())
                    layer.in_features = weight.shape[1]
                    layer.out_features = weight.shape[0]
                    layer.weight = torch.nn.Parameter(_unwrap_tensor(weight), requires_grad = False)
                    layer.bias = bias
                    layer.input_scale_ub = kwargs['input_scale_ub']
                    layer.weight_scale = torch.nn.Parameter(fp8_weight_scale, requires_grad = False)
                    layer.weight.input_scale_ub = kwargs['input_scale_ub']
                    layer.quant_method = "fbgemm_fp8"
                elif fp8_weight_scale.ndim == 2:
                    # FP8 dynamic quantized. transformers 5.0+ renamed
                    # bias -> has_bias and removed device.
                    if Version("transformers") < Version("5.0.0"):
                        fp8_kwargs = dict(in_features=0, out_features=0, bias=has_bias, dtype=dtype, block_size=kwargs['block_size'], activation_scheme=kwargs['activation_scheme'], device=get_target_device())
                    else:
                        fp8_kwargs = dict(in_features=0, out_features=0, has_bias=has_bias, dtype=dtype, block_size=kwargs['block_size'], activation_scheme=kwargs['activation_scheme'])
                    layer = FP8Linear(**_accepted_kwargs(FP8Linear, fp8_kwargs))
                    layer.in_features = weight.shape[1]
                    layer.out_features = weight.shape[0]
                    layer.weight = torch.nn.Parameter(_unwrap_tensor(weight), requires_grad = False)
                    layer.bias = bias
                    layer.weight_scale_inv = torch.nn.Parameter(fp8_weight_scale, requires_grad = False)
                    layer.quant_method = "fp8"
            elif f"{layer_name}.weight.quant_state" in quant_state_dict:
                # Only 4-bit weights need bitsandbytes; 16-bit and fp8 loads must work without it installed.
                from bitsandbytes.nn.modules import Linear4bit, Params4bit
                quant_state = quant_state_dict[f"{layer_name}.weight.quant_state"]
                layer = Linear4bit(0, 0, device = get_target_device(), bias = has_bias, compute_dtype = compute_dtype, **kwargs)
                layer.in_features  = quant_state.shape[1]
                layer.out_features = quant_state.shape[0]
                layer.weight = Params4bit(data = weight, requires_grad = False, **kwargs)
                layer.weight.quant_state = quant_state
                layer.bias = bias

                # Must override or else Bitsandbytes will error
                layer.to = partial(_override_to, layer)
                layer.weight.to = partial(_override_to, layer.weight)

            elif (layer_name.endswith(".conv1d") and ("linear_attn" in layer_name or ".mixer." in layer_name)) or layer_name.endswith(".conv.conv"):
                # Qwen3.5 GDN / Nemotron-H Mamba / LFM2 depthwise Conv1d: rebuild with real channels/kernel/groups.
                from torch.nn import Conv1d
                conv_weight = _unwrap_tensor(weight)
                channels = conv_weight.shape[0]
                kernel_size = conv_weight.shape[-1]
                layer = Conv1d(
                    in_channels = channels,
                    out_channels = channels,
                    kernel_size = kernel_size,
                    groups = channels,
                    padding = kernel_size - 1,
                    bias = has_bias,
                    device = get_target_device(),
                )
                layer.weight = torch.nn.Parameter(conv_weight, requires_grad = False)
                layer.bias = bias
            elif not any(x in layer_name for x in layernorm_names):
                layer = Linear(0, 0, device = get_target_device(), bias = has_bias)
                # A tensor parallel shard keeps the whole layer's in / out features (PEFT sizes LoRA from them).
                tp_layout = vllm_tp_layout(weight)
                full_shape = tp_layout[1] if tp_layout is not None else weight.shape
                layer.in_features  = full_shape[1]
                layer.out_features = full_shape[0]
                # vLLM 0.11.1+ wraps .weight as ModelWeightParameter; unwrap to data.
                # https://github.com/vllm-project/vllm/commit/de94289a98d7ec52a5ef02719e01a1db8b505170#diff-7d6145ac4ba084231a441c2056c7fca23c3bae33e6542f4f602a6c9d4d2da64dL199-R208
                layer.weight = torch.nn.Parameter(_unwrap_tensor(weight), requires_grad = False)
                if tp_layout is not None: layer.weight._unsloth_vllm_tp = tp_layout
                layer.bias = bias
            else:
                # LayerNorms (including vision norms)
                weight_param = torch.nn.Parameter(_unwrap_tensor(weight), requires_grad=False)
                layer_name_br = re.sub(r"\.([\d]{1,})\.", r"[\1].", layer_name)
                exec(f"new_model.{layer_name_br}.weight = None")
                exec(f"new_model.{layer_name_br}.weight = weight_param")
                if bias is not None:
                    exec(f"new_model.{layer_name_br}.bias = None")
                    exec(f"new_model.{layer_name_br}.bias = bias")
                continue
            pass

            # model.layers.0.* -> model.layers[0].*
            layer_name = re.sub(r"\.([\d]{1,})", lambda x: f"[{x.group(1)}]", layer_name)
            exec(f"new_model.{layer_name} = layer")
    pass

    set_additional_modules(new_model, quant_state_dict, config)
    new_model = finalize_huggingface_model(
        new_model,
        original_meta_model,
        config,
        dtype,
        quantization_config = quantization_config,
        bnb_config = bnb_config,
    )
    _align_mla_softmax_scale(new_model, config)
    if is_qwen4_exp_config(config):
        install_qwen4_exp_shared_tensors(new_model, quant_state_dict, config)
    if is_vision_model and _is_gemma4_config(config):
        _load_gemma4_audio_from_checkpoint(
            new_model, config,
            checkpoint_source = getattr(quant_state_dict, "_unsloth_checkpoint_source", None),
        )
    # finalize copies every buffer from the meta template (e.g. zeroed LFM2-MoE expert_bias)
    for parent, attr_name, raw_value in loaded_buffers:
        parent._buffers[attr_name] = raw_value

    if flattened_vision_towers and original_meta_model is not None:
        problems = vision_tower_census(new_model, original_meta_model, flattened_vision_towers)
        if problems:
            listed = "\n".join(f"  {name}: {problem}" for name, problem in problems[:20])
            raise RuntimeError(
                f"Unsloth: rebuilt vision tower does not match the HF model ({len(problems)} problems):\n{listed}"
            )

    # Must override or else Bitsandbytes will error
    new_model.to = partial(_override_to, new_model)
    new_model.eval()

    # Cleanup
    collect_garbage(after = _device_empty_cache)

    if len(skipped_layernorms) != 0:
        print(f"Unsloth: Just some info: will skip parsing {list(set(skipped_layernorms))}")
    # patch_model_and_tokenizer reads this: the loader's dtype may differ (see _shared_weight_dtype).
    new_model._unsloth_vllm_dtype = dtype
    # Unsloth routes these packed layers to its W4A16 NVFP4 kernels (compressed-tensors' own layout).
    new_model._unsloth_vllm_nvfp4_layers = nvfp4_layers
    return _normal_tensors_after_rebuild(new_model, quant_state_dict)
pass


def _routed_expert_share(config, expert_parallel_size):
    """Largest per-rank share of the routed experts under EP: vLLM's linear placement gives rank 0 ceil(E / ep)."""
    ep = max(int(expert_parallel_size or 1), 1)
    if ep == 1: return 1.0
    for c in (config, getattr(config, "text_config", None)):
        if c is None: continue
        for key in ("num_experts", "num_local_experts", "n_routed_experts"):
            n = _config_get(c, key)
            if isinstance(n, int) and n > 0: return -(-n // ep) / n
    return 1.0 / ep
pass


def vllm_weights_memory_usage(config, load_in_4bit = False, load_in_8bit = False, expert_parallel_size = 1):
    # Meta-device count, so MoE experts and vision towers are included; None = use the formula.
    import fnmatch
    import transformers
    from .meta_init import init_empty_weights_no_alloc

    quant_config = getattr(config, "quantization_config", None) or {}
    if not isinstance(quant_config, dict): quant_config = quant_config.to_dict()
    quant_method = quant_config.get("quant_method", None)
    if not quant_config and any(
        getattr(getattr(config, key, None), "quantization_config", None)
        for key in ("text_config", "vision_config", "audio_config")
    ):
        return None
    # Same packing factors as approximate_vllm_memory_usage
    if quant_method in (None, "bitsandbytes"):
        quantized_bytes = 2 / (16/5) if load_in_4bit else 2 / (8/5) if load_in_8bit else 2
    elif quant_method in ("fp8", "fbgemm_fp8"):
        quantized_bytes = 2 / (8/5)
    elif quant_method == "mxfp4":
        quantized_bytes = 17 / 32 # 4-bit values + one 8-bit scale per 32
    elif quant_method in ("awq", "gptq") and not quant_config.get("modules_in_block_to_quantize", None):
        quantized_bytes = quant_config.get("bits", 4) / 8 * 1.125
    else:
        return None

    meta_model = None
    for auto_class in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        auto_class = getattr(transformers, auto_class, None)
        if auto_class is None: continue
        try:
            with init_empty_weights_no_alloc():
                meta_model = auto_class.from_config(config)
            break
        except Exception:
            continue
    if meta_model is None: return None
    try:
        meta_model.tie_weights()
    except Exception:
        pass

    # Skip-entry matching is anchored: model.layers.0 never matches vision_tower...layers.0.
    def _norm(name):
        return "." + ".".join(x for x in name.split(".") if x != "model") + "."
    skip_modules = []
    for key in ("llm_int8_skip_modules", "modules_to_not_convert", "ignored_layers"):
        skip_modules += quant_config.get(key, None) or []
    def _skipped(name):
        name = _norm(name)
        names = (name, name[len(".language_model"):]) if name.startswith(".language_model.") else (name,)
        for module in skip_modules:
            if "." not in module:
                if fnmatch.fnmatchcase(name, "*." + module + ".*"): return True
            elif any(fnmatch.fnmatchcase(x, _norm(module) + "*") for x in names):
                return True
        return False
    # Qwen4Exp's n-gram table: vLLM keeps it on CPU unless VLLM_PLE_CPU_OFFLOAD=0.
    no_placement = getattr(meta_model, "_no_placement_params", None) or []
    keep_full = [
        "." + x + "." for key in ("_keep_in_fp32_modules", "_keep_in_fp32_modules_strict")
        for x in (getattr(meta_model, key, None) or [])
    ]
    if os.environ.get("VLLM_PLE_CPU_OFFLOAD", "1").strip() == "0": no_placement = []

    # Quantizers pack Linear / Conv1D and stacked expert weights, never embeddings or convs.
    unpacked_types = (torch.nn.Embedding, torch.nn.modules.conv._ConvNd)
    from transformers.pytorch_utils import Conv1D
    linear_types = (torch.nn.Linear, Conv1D)
    expert_share = _routed_expert_share(config, expert_parallel_size)
    weight_bytes, seen = 0, set()
    for module_name, module in meta_model.named_modules():
        for param_name, param in module.named_parameters(recurse = False):
            if id(param) in seen: continue
            seen.add(id(param))
            name = f"{module_name}.{param_name}" if module_name else param_name
            if any(name == x or name.endswith("." + x) for x in no_placement): continue
            packable = (isinstance(module, linear_types) and param.ndim == 2) or \
                (param.ndim == 3 and not isinstance(module, unpacked_types))
            quantized = packable and "lm_head" not in name and not _skipped(name) \
                and not any(x in "." + name + "." for x in keep_full)
            param_bytes = param.numel() * (quantized_bytes if quantized else 2)
            if ".experts." in "." + name: param_bytes = param_bytes * expert_share
            weight_bytes += param_bytes
    del meta_model
    return int(weight_bytes)
pass


def vision_max_num_seqs(
    approx_max_num_seqs,
    max_num_seqs,
    config,
    max_num_batched_tokens,
    memory_left_for_kv_cache_gb,
    vllm_version = "0.0.0",
):
    if max_num_seqs not in (None, 256):
        return max_num_seqs
    # vLLM < 0.11 can still run V0, whose profiler gives every sequence an image.
    if Version(vllm_version) < Version("0.11.0"):
        return 1
    # V1 caps profiled images by the encoder budget (max_num_batched_tokens), not max_num_seqs.
    seqs = approx_max_num_seqs
    if Version(vllm_version) < Version("0.12.0"):
        # vLLM 0.11 pads each dummy image to (encoder budget, hidden_size); 0.12 to its own size.
        text_config = getattr(config, "text_config", None) or config
        hidden_size = _config_get(text_config, "hidden_size", 0) or 0
        if hidden_size:
            item_bytes = max_num_batched_tokens * hidden_size * 2
            kv_bytes = memory_left_for_kv_cache_gb * 1024 * 1024 * 1024
            seqs = min(seqs, max(int(0.1 * kv_bytes / item_bytes), 1))
    cap = os.environ.get("UNSLOTH_VLLM_VISION_MAX_NUM_SEQS", "").strip()
    if cap.isdigit():
        seqs = min(seqs, max(int(cap), 1))
    return seqs
pass


def _kv_cache_elements_per_token(config):
    """KV cache elements per token: (layers growing with the sequence, [(sliding_window, elements)]).
    Uses the real head_dim / KV heads per layer, MLA's latent cache, and skips linear-attention
    (constant state) and KV-shared layers. Unknown layouts count as full attention."""
    hd       = config.hidden_size
    n_layers = config.num_hidden_layers
    n_heads  = _config_get(config, "num_attention_heads", 1) or 1
    kv_lora_rank = getattr(config, "kv_lora_rank", None)
    rope_dim = getattr(config, "qk_rope_head_dim", None) or 0
    mla_head_dim = None
    if kv_lora_rank:
        if os.environ.get("VLLM_MLA_DISABLE", "0") in ("0", ""):
            return (kv_lora_rank + rope_dim) * n_layers, []
        mla_head_dim = (getattr(config, "qk_nope_head_dim", None) or 0) + rope_dim or None

    layer_types = getattr(config, "layer_types", None)
    layer_types = list(layer_types) if layer_types is not None else []
    if len(layer_types) != n_layers: layer_types = ["full_attention"] * n_layers
    per_layer = getattr(config, "per_layer_config", None)
    try:
        per_layer = list(per_layer) if per_layer is not None else []
    except Exception:
        per_layer = []
    if len(per_layer) != n_layers: per_layer = [None] * n_layers
    n_shared = getattr(config, "num_kv_shared_layers", None) or 0
    sliding_window = getattr(config, "sliding_window", None)

    def _get(layer, name):
        value = getattr(layer, name, None) if layer is not None else None
        if value is None:
            try:
                value = getattr(config, name, None)
            except Exception:
                value = None
        return value

    full, sliding = 0, {}
    for i, (layer_type, layer) in enumerate(zip(layer_types, per_layer)):
        if i >= n_layers - n_shared: break
        if layer_type in ("linear_attention", "mamba", "conv"): continue
        head_dim   = mla_head_dim or _get(layer, "head_dim")
        n_kv_heads = _get(layer, "num_key_value_heads")
        if layer is None and layer_type == "full_attention":
            # Older Gemma-4 configs spell the full-attention shape as global_*.
            head_dim   = _get(None, "global_head_dim") or head_dim
            n_kv_heads = _get(None, "num_global_key_value_heads") or n_kv_heads
        if not head_dim: head_dim = hd // n_heads
        if not n_kv_heads: n_kv_heads = n_heads
        # vLLM caches head_size + head_size_v (MiMo-V2: v_head_dim != head_dim).
        v_head_dim = _get(layer, "v_head_dim") or head_dim
        elements = (head_dim + v_head_dim) * n_kv_heads
        window = _get(layer, "sliding_window") or sliding_window
        if layer_type == "sliding_attention" and window:
            sliding[window] = sliding.get(window, 0) + elements
        else:
            full += elements
    return full, sorted(sliding.items())
pass


def _kv_cache_tokens(memory_bytes, full_bytes, sliding_bytes, context_length, in_flight_tokens = 2 * 8192):
    """Longest single sequence the KV cache holds. vLLM keeps window - 1 + in-flight tokens per
    sliding layer (kv_cache_interface.SlidingWindowSpec); full layers grow with the sequence."""
    if memory_bytes <= 0: return 0
    caps = sorted((window + in_flight_tokens, b) for window, b in sliding_bytes)
    growing = full_bytes + sum(b for _, b in caps)
    used, start = 0, 0
    for cap, b in caps:
        if growing <= 0: break
        if used + (cap - start) * growing >= memory_bytes: break
        used += (cap - start) * growing
        start, growing = cap, growing - b
    if growing <= 0: return max(context_length, start)
    return int(start + (memory_bytes - used) / growing)
pass


def approximate_vllm_memory_usage(
    config,
    load_in_4bit = False,
    load_in_8bit = False,
    max_seq_length = 2048,
    gpu_memory_utilization = 0.8,
    enable_lora = True,
    max_lora_rank = 16,
    max_loras = 1,
    float8_kv_cache = False,
    account_for_gradients = True,
    parallel_sequences = 64,
    cuda_graph_overhead = True,
    weight_bytes = None,
    extra_weight_bytes = 0, # e.g. a speculative draft model's weights, inside the same gpu_memory_utilization
    max_num_batched_tokens = 8192, # chunked prefill budget; sliding-window layers keep window + 2x this
    tensor_parallel_size = 1, # per rank: 1 / tp of the weights, LoRA and KV heads
    expert_parallel_size = 1, # per rank: ceil(E / ep) routed experts and their LoRA (Unsloth's EP engine runs tp = 1)
    moe_lora_layout = None, # (is_3d, gated) of vLLM's expert LoRA wrapper; None reads it off config and vLLM
):
    # All Unsloth Zoo code licensed under LGPLv3
    # Gets approximate max model length and max num sequences

    free_memory, total_memory = get_mem_info()

    free_memory = gpu_memory_utilization * free_memory

    vocab_size = config.vocab_size
    hd = config.hidden_size
    context_length = config.max_position_embeddings
    n_experts   = _config_get(config, "num_experts") or _config_get(config, "num_local_experts") or 0
    # Early Gemma-4 configs name it expert_intermediate_size (vLLM reads both).
    moe_size    = _config_get(config, "moe_intermediate_size") or _config_get(config, "expert_intermediate_size")
    shared_size = _config_get(config, "shared_expert_intermediate_size") or 0
    is_moe      = bool(n_experts) and moe_size is not None

    mlp_size = _config_get(config, "intermediate_size")
    if mlp_size is None: mlp_size = moe_size if moe_size is not None else hd
    n_layers = config.num_hidden_layers
    n_kv_heads = _config_get(config, "num_key_value_heads", 1)
    n_heads    = _config_get(config, "num_attention_heads", 1)
    # Real head_dim (Qwen3 / Gemma-3 / gpt-oss); MLA's is rope-only and Gemma-4's raises, so both keep hidden_size / heads.
    try:
        head_dim = None if getattr(config, "kv_lora_rank", None) else getattr(config, "head_dim", None)
    except Exception:
        head_dim = None
    head_dim = head_dim or hd // n_heads
    q_size  = head_dim * n_heads
    kv_size = head_dim * n_kv_heads

    qkvo = q_size + kv_size + kv_size + q_size
    qkvo = qkvo * hd
    if is_moe:
        local_experts = n_experts * _routed_expert_share(config, expert_parallel_size)
        mlp = local_experts * (hd * moe_size) * 3 + (hd * shared_size) * 3 + hd * n_experts
        # enable_moe_block, not intermediate_size: Qwen3-MoE's leftover one builds no dense MLP.
        dense_size = _config_get(config, "intermediate_size")
        if _config_get(config, "enable_moe_block", False) and dense_size is not None:
            mlp += (hd * dense_size) * 3
    else:
        mlp  = (hd * mlp_size) * 3
    layernorms = 2 * hd
    embed_tokens = vocab_size * hd
    lm_head = 0 if getattr(config, "tie_word_embeddings", True) else vocab_size * hd

    qkvo_A = max_lora_rank * (hd * 3 + q_size) # o_proj reads the attention width
    qkvo_B = max_lora_rank * (q_size + kv_size + kv_size + hd)
    mlp_A  = hd * max_lora_rank * 2 + mlp_size * max_lora_rank
    mlp_B  = max_lora_rank * (mlp_size + mlp_size) + max_lora_rank * hd
    if is_moe:
        # 2D gated keeps separate gate and up w13 slices; 3D and non-gated keep one.
        if moe_lora_layout is None:
            moe_lora_layout = _vllm_moe_lora_layout(config) if enable_lora else (True, True)
        is_3d, gated = moe_lora_layout
        w13_slices = 1 if is_3d or not gated else 2
        w13_out = moe_size * (2 if is_3d or gated else 1)
        mlp_A = local_experts * max_lora_rank * (hd * w13_slices + moe_size)
        mlp_B = local_experts * max_lora_rank * (w13_out + hd)
        dense_sizes = [shared_size]
        if _config_get(config, "enable_moe_block", False):
            dense_sizes.append(_config_get(config, "intermediate_size") or 0)
        for size in dense_sizes:
            if not size: continue
            mlp_A += hd * max_lora_rank * 2 + size * max_lora_rank
            mlp_B += max_lora_rank * (size + size) + max_lora_rank * hd
    lora_elements = qkvo_A + qkvo_B + mlp_A + mlp_B
    lora_elements = lora_elements * max_loras
    # 2 bytes = float16 for LoRA
    lora_elements = lora_elements*n_layers * 2
    if not enable_lora: lora_elements = 0

    # Activation and gradient memory for LoRA; assumes 8bit Adam most likely (* 2 for momentum and variance).
    gradient_lora_elements  = lora_elements + lora_elements
    # Parameter left in float32
    parameter_lora_elements = lora_elements*4

    bsz = 2
    # Stays on hidden_size / heads: it sets vLLM's gpu_memory_utilization, and the real head_dim broke long-context loads.
    kv_size_hidden  = hd // n_heads * n_kv_heads
    activation_qkv  = max_seq_length * bsz * (hd + kv_size_hidden + kv_size_hidden)
    residual_memory = (max_seq_length * bsz)*2
    activation_mlp  = max_seq_length * bsz * (mlp_size + mlp_size)
    weights = mlp_size * hd
    maximum_activation = \
        activation_qkv + residual_memory + activation_mlp + weights
    # 2 bytes with 25% extra just in case
    maximum_activation = (maximum_activation*1.25) * 2
    if not account_for_gradients: maximum_activation = 0
    if total_memory - free_memory < maximum_activation:
        free_memory = total_memory - maximum_activation
    actual_gpu_memory_utilization = free_memory / total_memory

    # 2 bytes = float16
    total_quantizable_elements = (qkvo + mlp)*n_layers * 2
    total_float16_elements     = (layernorms + embed_tokens + lm_head)*2
    # factor = 16/5 if load_in_4bit else 1 # Should be 4.5 but use 5
    factor = 1
    if load_in_4bit: factor = 16/5
    elif load_in_8bit: factor = 8/5 # Very vague approximation. Will fix later
    if weight_bytes is None:
        weight_bytes = total_quantizable_elements / factor + total_float16_elements
    tp = max(int(tensor_parallel_size or 1), 1)
    bytes_for_model = weight_bytes + lora_elements
    if tp > 1: bytes_for_model = bytes_for_model / tp
    bytes_for_model = bytes_for_model + int(extra_weight_bytes or 0)

    # KV cache size (float16 is 2 bytes. float8 is 1.25 bytes)
    float_bytes = 1.25 if float8_kv_cache else 2
    if tp > 1: float_bytes = float_bytes / tp
    full_kv_elements, sliding_kv_elements = _kv_cache_elements_per_token(config)
    memory_left_for_kv_cache = free_memory - bytes_for_model

    # CUDA graph overhead: each graph's activations scale with hidden_size and num_layers (0.15-0.5
    # GiB for 1B-8B); ~172 graphs with FULL_AND_PIECEWISE = 51 sizes x 2 lora + 35 x 2 decode.
    if cuda_graph_overhead:
        num_cuda_graphs = 172
        per_graph_estimate = hd * n_layers * 4  # bytes, rough per-graph activation estimate
        _cuda_graph_overhead = num_cuda_graphs * per_graph_estimate
        _cuda_graph_overhead = max(_cuda_graph_overhead, int(0.15 * 1024**3))  # floor at 0.15 GiB
        _cuda_graph_overhead = min(_cuda_graph_overhead, int(1.0 * 1024**3))   # cap at 1.0 GiB
        memory_left_for_kv_cache -= _cuda_graph_overhead

    if memory_left_for_kv_cache <= 0: memory_left_for_kv_cache = 0

    max_num_batched_tokens = _kv_cache_tokens(
        0.95 * memory_left_for_kv_cache,
        full_kv_elements * float_bytes,
        [(window, elements * float_bytes) for window, elements in sliding_kv_elements],
        context_length,
        in_flight_tokens = 2 * max(int(max_num_batched_tokens or 0), 8192),
    )
    max_num_batched_tokens = (max_num_batched_tokens // 256) * 256
    # Assuming all requests output max_seq_length, get theoretical max requests
    approx_max_num_seqs = int(max_num_batched_tokens / max_seq_length)

    # GB for KV cache
    memory_left_for_kv_cache_gb = memory_left_for_kv_cache / 1024 / 1024 / 1024

    return \
        max_num_batched_tokens, approx_max_num_seqs, \
        actual_gpu_memory_utilization, memory_left_for_kv_cache_gb
pass


def _vllm_scheduler_table(memory_left_for_kv_cache_gb):
    """(max_num_batched_tokens, max_num_seqs) for the estimated KV cache GB (see the benchmarks in load_vllm)."""
    gb = memory_left_for_kv_cache_gb
    if   gb <=  2: return 2048, 8   # - 8
    elif gb <=  4: return 2048, 16  # - 16
    elif gb <=  8: return 4096, 32  # - 16
    elif gb <= 12: return 4096, 48  # - 16
    elif gb <= 16: return 6144, 64  # Default
    elif gb <= 24: return 6144, 80  # + 16
    elif gb <= 40: return 8192, 96  # + 16
    elif gb <= 48: return 8192, 112 # + 16
    elif gb <= 80: return 8192, 128 # + 16
    elif gb >  80: return 8192, 256 # + 16
    return None
pass

def _fit_max_seq_length_to_kv_cache(max_seq_length, kv_cache_tokens):
    # Report the requested length, not the clamped one: printing 256 twice hid why prompts failed (#2666).
    requested = max_seq_length
    if kv_cache_tokens <= 0:
        max_seq_length = kv_cache_tokens = 256
    if kv_cache_tokens <= max_seq_length:
        if kv_cache_tokens < requested:
            print(
                f"Unsloth: Your GPU cannot handle sequence lengths of {requested} due to limited GPU memory.\n"\
                f"Unsloth: Your GPU can only handle approximately the maximum sequence length of {kv_cache_tokens}.\n"\
                "Unsloth: vLLM will reject prompts longer than this. Increase `gpu_memory_utilization`, "\
                "lower `max_seq_length` or use a smaller model to allow longer sequences."
            )
        max_seq_length = kv_cache_tokens
    return max_seq_length
pass


@functools.cache
def get_lora_supported_ranks():
    possible_max_ranks = [8, 16, 32, 64, 128, 256, 320, 512]
    try:
        import vllm.config.lora
        if hasattr(vllm.config.lora, "MaxLoRARanks"):
            possible_max_ranks = str(vllm.config.lora.MaxLoRARanks)
        else:
            lora_config = inspect.getsource(vllm.config.lora)
            text = "possible_max_ranks"
            l = lora_config.find(text)
            if l != -1:
                r = lora_config.find("\n", l + len(text))
                possible_max_ranks = lora_config[l : r]
    except:
        pass
    if type(possible_max_ranks) is str:
        possible_max_ranks = re.findall(r"[\d]{1,}", possible_max_ranks)
        possible_max_ranks = [int(x) for x in possible_max_ranks]
    return possible_max_ranks
pass


def determine_max_lora_rank(lora_rank = 16):
    """vLLM doesn't allow any LoRA rank, so we need to get the next largest"""
    possible_max_ranks = get_lora_supported_ranks()
    for max_lora_rank in possible_max_ranks:
        if max_lora_rank >= lora_rank:
            return max_lora_rank
    raise RuntimeError(
        f"Unsloth: vLLM does not support LoRA ranks of {lora_rank}.\n"\
        f"Only `{possible_max_ranks}` is supported."
    )
pass


def _config_has_gdn_layers(config) -> bool:
    # All Unsloth Zoo code licensed under LGPLv3
    text_config = getattr(config, "text_config", None) or config
    if getattr(text_config, "linear_key_head_dim", None) is not None: return True
    return "linear_attention" in (getattr(text_config, "layer_types", None) or ())
pass


def _gdn_prefill_kwarg_mismatch(vllm_caller, flashinfer_fn, callee = "chunk_gated_delta_rule_fi"):
    """Keywords `vllm_caller` passes to `callee` that `flashinfer_fn` does not accept, or None."""
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        tree = ast.parse(inspect.getsource(vllm_caller))
        params = inspect.signature(inspect.unwrap(flashinfer_fn)).parameters
    except (OSError, TypeError, ValueError, SyntaxError):
        return None
    passed = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == callee:
            passed.update(k.arg for k in node.keywords if k.arg is not None)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()): return None
    missing = sorted(passed - set(params))
    return missing or None
pass


def _flashinfer_gdn_prefill_mismatch():
    """Why vLLM's FlashInfer GDN prefill call cannot run here, or None.

    vLLM picks FlashInfer for GDN prefill from the GPU alone, then calls
    flashinfer.gdn_prefill.chunk_gated_delta_rule with its own release's keywords
    (vLLM 0.31 passes backend=, which flashinfer 0.6.x lacks), so probe the call.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
        caller = gdn.fi_chunk_gated_delta_rule
    except Exception:
        return None
    try:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule
    except Exception as error:
        return f"flashinfer.gdn_prefill is not importable ({type(error).__name__})"
    missing = _gdn_prefill_kwarg_mismatch(caller, chunk_gated_delta_rule)
    if missing:
        return f"the installed flashinfer's chunk_gated_delta_rule lacks {missing}"
    return None
pass


def vllm_supports_flashinfer(config) -> bool:
    """Approximate check for vLLM FLASHINFER support: looks up the model in
    ModelRegistry, then inspects for an `attn_backend not in {...}` guard that
    excludes FLASHINFER (e.g. Qwen3-VL does not work with flashinfer)."""
    try:
        from vllm.model_executor.models.registry import ModelRegistry
    except Exception as e:
        print(
            "Unsloth: Failed loading vLLM's model registry "
            f"during `vllm_supports_flashinfer`.\n{e}"
        )
        return True

    architectures = getattr(config, "architectures", None) or []
    if isinstance(architectures, str):
        architectures = [architectures]

    # --- Get the vLLM model class without using resolve_model_cls() ---
    model_cls = None
    for arch in architectures:
        registered = getattr(ModelRegistry, "models", {}).get(arch)
        if registered is None:
            continue
        try:
            # _BaseRegisteredModel.load_model_cls() – works across versions
            model_cls = registered.load_model_cls()
            break
        except Exception as e:
            print(
                f"Unsloth: Failed loading vLLM model class for arch {arch} "
                f"during `vllm_supports_flashinfer`.\n{e}"
            )
            return True

    if model_cls is None:
        # Unknown architecture for vLLM; let vLLM handle it and don't block FLASHINFER.
        return True

    module = inspect.getmodule(model_cls)
    if module is None:
        return True

    def _module_disallows_flashinfer(module) -> bool:
        ATTENTION_BACKEND_GUARD_REGEX = re.compile(
            r"if\s+self\.attn_backend\s+not\s+in\s*{\s*(?P<body>.*?)\s*}:",
            re.DOTALL,
        )
        try:
            source = inspect.getsource(module)
        except Exception:
            # Can't inspect source – don't claim FLASHINFER is disallowed.
            return False

        matches = list(ATTENTION_BACKEND_GUARD_REGEX.finditer(source))
        if not matches:
            return False

        for m in matches:
            body = m.group("body")
            if "FLASHINFER" in body:
                return False

        # Guards exist but none allow FLASHINFER, as in the Qwen3-VL pattern { FLASH_ATTN, TORCH_SDPA, ROCM_AITER_FA }.
        return True

    return not _module_disallows_flashinfer(module)
pass


# FlashInferBackend.get_supported_head_sizes() in vLLM 0.10.2 - 0.12.0; forcing it for other sizes fails init.
_VLLM_FLASHINFER_HEAD_SIZES = frozenset((64, 128, 256))


def _vllm_flashinfer_head_size_ok(config) -> bool:
    """False if any head size is outside FlashInfer's (e.g. Phi-3 96, MLA); unknown counts as unsupported."""
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    except Exception:
        text_config = config
    if any(getattr(text_config, k, None) for k in ("kv_lora_rank", "q_lora_rank")):
        return False  # MLA: vLLM sizes the cache from kv_lora_rank + qk_rope_head_dim
    sizes = set()
    # Same order as vLLM 0.11.2 ModelConfig.get_head_size: head_dim, hidden_size_per_head (PLaMo2), then the division.
    head_dim = _config_get(text_config, "head_dim") or getattr(text_config, "hidden_size_per_head", None)
    if getattr(text_config, "model_type", None) == "zamba2":
        head_dim = getattr(text_config, "attention_head_dim", None) or head_dim
    if not head_dim:
        hidden = getattr(text_config, "hidden_size", None)
        heads = _config_get(text_config, "num_attention_heads")
        if not hidden or not heads:
            return False
        head_dim = hidden // heads
    sizes.add(head_dim)
    try:  # _config_get keeps only the largest per-layer value; every layer's head size must fit
        per_layer = getattr(text_config, "per_layer_config", None)
        sizes.update(v for v in (getattr(layer, "head_dim", None) for layer in (list(per_layer) if per_layer is not None else ())) if v)
    except Exception:
        pass
    global_head_dim = _config_get(text_config, "global_head_dim")  # Gemma-4 full-attention layers
    if global_head_dim:
        sizes.add(global_head_dim)
    return all(isinstance(x, int) and x in _VLLM_FLASHINFER_HEAD_SIZES for x in sizes)
pass


def _get_torchao_fp8_config(fp8_mode: str):
    """Float8DynamicActivationFloat8WeightConfig for load_in_fp8=True."""
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        PerBlock,
        PerRow,
    )

    if fp8_mode == "row":
        granularity = PerRow()
    elif fp8_mode == "block":
        granularity = (PerBlock([1, 128]), PerBlock([128, 128]))
    else:
        raise ValueError("Unsloth: `load_in_fp8` supports only 'row' or 'block'")

    return Float8DynamicActivationFloat8WeightConfig(
        granularity = granularity,
        activation_value_lb = 1e-12,
        # Else the conversion turns torch.compile's kernel tuner on for the whole process: the first step takes minutes.
        set_inductor_config = False,
    )


# load_in_fp8 maps to vLLM online FP8 since training rebuilds FP8Linear, which has a backward (torchao's does not);
# fp8_per_block needs vLLM >= 0.20, fp8_per_channel >= 0.24; vLLM 0.31 rejects quantization="fp8" for BF16.
_VLLM_ONLINE_FP8_SCHEMES = {"row": "fp8_per_channel", "block": "fp8_per_block"}


def _get_vllm_online_fp8_quantization(fp8_mode, quantization_methods = None, device_capability = None):
    """vLLM's native online FP8 `quantization=` name for fp8_mode, or None when the installed
    vLLM lacks it (callers then fall back to torchao). UNSLOTH_VLLM_ONLINE_FP8=torchao forces
    the torchao path, =native skips the Blackwell block fallback below."""
    if fp8_mode not in _VLLM_ONLINE_FP8_SCHEMES:
        raise ValueError("Unsloth: `load_in_fp8` supports only 'row' or 'block'")
    choice = os.environ.get("UNSLOTH_VLLM_ONLINE_FP8", "auto").lower()
    if choice == "torchao":
        return None
    if device_capability is None:
        try:
            device_capability = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
        except Exception:
            device_capability = None
    if quantization_methods is None:
        try:
            from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS
            quantization_methods = QUANTIZATION_METHODS
        except Exception:
            return None
    scheme = _VLLM_ONLINE_FP8_SCHEMES[fp8_mode]
    if scheme not in quantization_methods:
        return None
    # vLLM 0.29 - 0.31 online block scales break DeepGEMM on Blackwell; keep torchao there.
    if fp8_mode == "block" and choice != "native" and device_capability is not None and device_capability[0] >= 10:
        print(
            "Unsloth: vLLM's online per-block FP8 crashes on Blackwell GPUs, so `load_in_fp8 = 'block'` "
            "uses torchao, which can generate but cannot backprop. To train, use `load_in_fp8 = True` "
            "(row-wise FP8) or a pre-quantized block FP8 checkpoint. UNSLOTH_VLLM_ONLINE_FP8=native "
            "forces vLLM's per-block path."
        )
        return None
    return scheme


# vLLM block-FP8 linear kernels that rewrite the weight or its scales in place, so training can no longer share them:
# FP8 Marlin / Humming repack the weight into int32 tiles; DeepGEMM (and FlashInfer's DeepGEMM dispatch) turns the
# [N / 128, K / 128] scales into its packed per-row layout (Qwen3-0.6B q_proj [4096, 2] on an RTX PRO 6000).
_VLLM_REPACKING_FP8_BLOCK_KERNELS = (
    "MarlinFP8ScaledMMLinearKernel", "HummingFP8ScaledMMLinearKernel",
    "DeepGemmFp8BlockScaledMMKernel", "FlashInferFp8DeepGEMMDynamicBlockScaledKernel",
)
# Block-FP8 kernels that keep the checkpoint layout, fastest first, with their --linear-backend name.
_VLLM_LAYOUT_KEEPING_FP8_BLOCK_BACKENDS = (
    ("CutlassFp8BlockScaledMMKernel", "cutlass"), ("TritonFp8BlockScaledMMKernel", "triton"),
)


def _vllm_fp8_block_supported_kernels(device_capability = None):
    """Block-FP8 linear kernels vLLM's automatic selection would consider on this GPU, in its priority order
    (prioritize_humming, VLLM_DISABLED_KERNELS, then each kernel's is_supported), or None when this vLLM has
    no such kernel list. vLLM >= 0.29 lists FP8 Marlin ahead of Triton and no longer limits it to GPUs below
    sm89, so on an L4 (sm89: no CUTLASS block FP8, no DeepGEMM) Marlin wins."""
    try:
        import vllm.model_executor.kernels.linear as vllm_linear
        from vllm.platforms import current_platform
        import vllm.envs as vllm_envs
    except Exception:
        return None
    kernels = getattr(vllm_linear, "_POSSIBLE_FP8_BLOCK_KERNELS", None)
    if not isinstance(kernels, dict):
        return None
    kernels = list(kernels.get(getattr(current_platform, "_enum", None), []))
    if device_capability is None:
        capability = current_platform.get_device_capability()
        if capability is None:
            return None
        device_capability = capability[0] * 10 + capability[1]
    prioritize_humming = getattr(vllm_linear, "prioritize_humming", None)
    if prioritize_humming is not None:
        try:
            kernels = prioritize_humming(kernels, device_capability)
        except Exception:
            pass
    disabled = getattr(vllm_envs, "VLLM_DISABLED_KERNELS", None) or ()
    supported = []
    for kernel in kernels:
        if kernel.__name__ in disabled:
            continue
        try:
            ok, _ = kernel.is_supported(device_capability)
        except Exception:
            continue
        if ok:
            supported.append(kernel.__name__)
    return supported


def _vllm_fp8_block_auto_kernel(device_capability = None):
    """Name of the kernel vLLM's automatic selection gives a block-FP8 linear on this GPU, or None."""
    supported = _vllm_fp8_block_supported_kernels(device_capability)
    return supported[0] if supported else None


def _kernel_config_get(kernel_config, key):
    if isinstance(kernel_config, dict):
        return kernel_config.get(key)
    return getattr(kernel_config, key, None)


def _vllm_fp8_block_share_backend_args(engine_args, good_keys, device_capability = None):
    """Engine args that keep vLLM's block-FP8 linear weights in their checkpoint layout so training can share them.

    The training model is built from vLLM's own weight tensors. On vLLM >= 0.29 an sm89 GPU runs block FP8 on FP8
    Marlin, which repacks each weight into int32 tiles in place (Qwen3-0.6B qkv [4096, 1024] float8 -> [64, 16384]
    int32), and the training forward fails with "mat1 and mat2 shapes cannot be multiplied". Where DeepGEMM is
    installed (sm90, sm120), it rewrites the block scales into its own layout. This pins the fastest kernel that keeps
    the layout, CUTLASS block FP8 (sm90+), else Triton (what vLLM <= 0.28 ran on sm89), for block FP8 only. Returns
    (args to merge, message), or ({}, None) when the automatic pick already keeps the layout or the user chose a
    linear backend."""
    supported = _vllm_fp8_block_supported_kernels(device_capability)
    if not supported or supported[0] not in _VLLM_REPACKING_FP8_BLOCK_KERNELS:
        return {}, None
    picked = supported[0]
    backend = next((name for kernel, name in _VLLM_LAYOUT_KEEPING_FP8_BLOCK_BACKENDS if kernel in supported), None)
    if backend is None:
        return {}, None
    user_kernel_config = engine_args.get("kernel_config")
    if engine_args.get("linear_backend", "auto") != "auto" or (
        user_kernel_config is not None and (
            _kernel_config_get(user_kernel_config, "linear_backend") not in (None, "auto")
            or (_kernel_config_get(user_kernel_config, "linear_backend_per_quant") or {}).get("fp8_block_w8a8")
        )
    ):
        return {}, None
    message = (
        f"Unsloth: vLLM would run block FP8 linears on {picked}, which rewrites the weights training shares, "
        f"so vLLM uses its {backend} block FP8 kernel instead."
    )
    try:
        from vllm.config import KernelConfig
        has_per_quant = "linear_backend_per_quant" in (
            getattr(KernelConfig, "__dataclass_fields__", None) or getattr(KernelConfig, "model_fields", None) or {}
        )
    except Exception:
        has_per_quant = False
    if has_per_quant and "kernel_config" in good_keys:
        if user_kernel_config is None:
            kernel_config = {}
        elif isinstance(user_kernel_config, dict):
            kernel_config = dict(user_kernel_config)
        else:
            # A KernelConfig object: fill the per-quant override on a copy.
            import copy
            kernel_config = copy.deepcopy(user_kernel_config)
            per_quant = dict(getattr(kernel_config, "linear_backend_per_quant", None) or {})
            per_quant["fp8_block_w8a8"] = backend
            kernel_config.linear_backend_per_quant = per_quant
            return {"kernel_config": kernel_config}, message
        per_quant = dict(kernel_config.get("linear_backend_per_quant") or {})
        per_quant["fp8_block_w8a8"] = backend
        kernel_config["linear_backend_per_quant"] = per_quant
        return {"kernel_config": kernel_config}, message
    if "linear_backend" in good_keys:
        # vLLM 0.29 has no per-quantization override; layer types without a kernel from that backend keep auto.
        return {"linear_backend": backend}, message
    return {}, None


def _vllm_fp8_repacked_weight_error(prefix, proj, qweight):
    """A clear error for an FP8 layer whose weight or scales vLLM rewrote for its kernel (FP8 Marlin, DeepGEMM),
    instead of a shape mismatch deep inside the training forward."""
    quant_method = getattr(proj, "quant_method", None)
    kernel = type(getattr(quant_method, "fp8_linear", None)).__name__
    return RuntimeError(
        f"Unsloth: vLLM rewrote the FP8 weight of {prefix} for its {kernel} kernel (weight {qweight.dtype} "
        f"{tuple(qweight.shape)}), so training cannot share it. Use a block FP8 kernel that keeps the checkpoint "
        "layout with kernel_config = {'linear_backend_per_quant': {'fp8_block_w8a8': 'cutlass'}} on sm90+ or "
        "'triton' on sm89 (linear_backend = ... on vLLM 0.29), or set fast_inference = False."
    )


def _vllm_online_fp8_moe_ignore(config):
    """`ignore` list for vLLM's native online FP8 on a sparse MoE model, else None.

    Routers stay 16-bit like FP8 checkpoints keep them; this also sidesteps vLLM 0.29's CUTLASS
    per-channel kernel, which asserts when it pads an output dim < 16 (an 8-expert router, a
    1-wide shared_expert_gate). The routed experts stay 16-bit as well: online FP8 experts use
    vLLM's online MoE methods, whose tensors the training model cannot share, so quantizing them
    would make the load fail after the engine was built. The linear layers are still FP8.
    """
    text_config = getattr(config, "text_config", None) or config
    if not any(_config_get(text_config, k) for k in ("num_experts", "num_local_experts", "n_routed_experts")):
        return None
    return [r"re:.*\.gate$", r"re:.*\.shared_expert_gate$", r"re:.*\.experts$"]
pass


# Fraction of decoder layers UNSLOTH_FP8_BF16_TAIL=1 keeps 16-bit (humans& NVFP4 RL, LMSYS FP8 RL: last 15%).
_FP8_BF16_TAIL_DEFAULT_FRAC = 0.15


def _fp8_bf16_tail_fraction():
    """UNSLOTH_FP8_BF16_TAIL: unset / 0 = off, 1 = the last 15% of decoder layers, a float in
    (0, 1) = that fraction (rounded up to whole layers)."""
    value = os.environ.get("UNSLOTH_FP8_BF16_TAIL", "0").strip().lower()
    if value in ("", "0", "0.0", "false", "off", "no"):
        return 0.0
    if value in ("1", "true", "on", "yes"):
        return _FP8_BF16_TAIL_DEFAULT_FRAC
    try:
        frac = float(value)
    except ValueError:
        frac = -1.0
    if not 0.0 < frac < 1.0:
        raise ValueError(
            f"Unsloth: UNSLOTH_FP8_BF16_TAIL={value!r} must be 0, 1 (the last 15% of decoder layers) "
            "or a fraction in (0, 1)."
        )
    return frac
pass


def _fp8_bf16_tail_layers(config, frac):
    """Indices of the last ceil(frac * num_hidden_layers) decoder layers."""
    if frac <= 0:
        return []
    text_config = getattr(config, "text_config", None) or config
    n = _config_get(text_config, "num_hidden_layers")
    if not isinstance(n, int) or n <= 0:
        return []
    k = min(n, math.ceil(frac * n - 1e-9))
    return list(range(n - k, n))
pass


def _vllm_online_fp8_bf16_tail_ignore(config):
    """`ignore` entries that keep the last decoder layers and every MoE shared expert 16-bit in
    vLLM's online FP8 (UNSLOTH_FP8_BF16_TAIL), else []. The trainer binds vLLM's tensors, so the
    same layers are 16-bit in both the rollout and the training forward."""
    layers = _fp8_bf16_tail_layers(config, _fp8_bf16_tail_fraction())
    if not layers:
        return []
    joined = "|".join(str(i) for i in layers)
    # Decoder layers only (model.layers.N / language_model.model.layers.N), never a vision encoder's.
    ignore = [rf"re:(.*\.)?(model|language_model)\.layers\.({joined})\."]
    # Qwen2 / 3 MoE shared_expert, DeepSeek / GLM shared_experts; the sigmoid gate is a router already.
    ignore.append(r"re:.*\.shared_experts?\.")
    return ignore
pass


# ---- compressed-tensors NVFP4 (nvfp4-pack-quantized) colocated rollouts ---------------------------------
# The trainer runs NVFP4 checkpoints W4A16 (packed weights, bf16 activations), so vLLM is handed the same
# checkpoint without its NVFP4 activation quantization: CompressedTensorsW4A4Fp4(use_a16 = True) (Marlin).
# Marlin repacks the weight into its own layout, so the compressed-tensors bytes are kept on the layer at load
# and the training model points at those (no second load from disk, no dense copy).

def _ct_quant_dict(config):
    quant = getattr(config, "quantization_config", None)
    if quant is None:
        return None
    if not isinstance(quant, dict):
        to_dict = getattr(quant, "to_dict", None)
        quant = to_dict() if callable(to_dict) else None
    if not isinstance(quant, dict) or quant.get("quant_method", None) != "compressed-tensors":
        return None
    return quant
pass


def _is_ct_nvfp4_args(args):
    """compressed-tensors QuantizationArgs (dict or object) for NVFP4: float, 4 bit, tensor_group, group 16."""
    if args is None:
        return False
    get = args.get if isinstance(args, dict) else (lambda k, d = None: getattr(args, k, d))
    value = lambda v: str(getattr(v, "value", v)) if v is not None else None
    return (
        value(get("type", None)) == "float"
        and get("num_bits", None) == 4
        and get("group_size", None) == 16
        and value(get("strategy", None)) == "tensor_group"
        and get("symmetric", True) is not False
    )
pass


def _ct_nvfp4_groups(config):
    """{group name: group dict} of the compressed-tensors config groups whose weights are NVFP4."""
    quant = _ct_quant_dict(config)
    if quant is None:
        return {}
    groups = quant.get("config_groups", None) or {}
    return {
        name: group for name, group in groups.items()
        if isinstance(group, dict) and _is_ct_nvfp4_args(group.get("weights", None))
    }
pass


def _vllm_nvfp4_a16_quantization_config(config):
    """The compressed-tensors config with NVFP4 activation quantization dropped, so vLLM builds the W4A16
    scheme the trainer runs. None when nothing changes or UNSLOTH_VLLM_NVFP4_A16=0 (keep the checkpoint's)."""
    if os.environ.get("UNSLOTH_VLLM_NVFP4_A16", "1") == "0":
        return None
    groups = _ct_nvfp4_groups(config)
    if not any(_is_ct_nvfp4_args(group.get("input_activations", None)) for group in groups.values()):
        return None
    quant = copy.deepcopy(_ct_quant_dict(config))
    for name in groups:
        group = quant["config_groups"][name]
        if _is_ct_nvfp4_args(group.get("input_activations", None)):
            group["input_activations"] = None
    return quant
pass


# Set by load_vllm while the engine loads an NVFP4 checkpoint, so only training loads keep the extra copy.
_UNSLOTH_KEEP_NVFP4_CT_WEIGHTS = False
# Set while a W4A4 checkpoint loads as W4A16: its input_global_scale tensors still need a place to land.
_UNSLOTH_NVFP4_DROP_INPUT_SCALES = False


def _patch_vllm_nvfp4_keep_compressed_tensors_weights():
    """Keep each NVFP4 layer's compressed-tensors (weight_packed, weight_scale, weight_global_scale) as
    `_unsloth_nvfp4_ct` before vLLM converts them to its kernel layout. Returns False if vLLM lacks the scheme."""
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4 import (
            CompressedTensorsW4A4Fp4,
        )
    except Exception:
        return False
    original = CompressedTensorsW4A4Fp4.process_weights_after_loading
    if getattr(original, "_unsloth_keeps_ct_weights", False):
        return True
    original_create = CompressedTensorsW4A4Fp4.create_weights

    @functools.wraps(original_create)
    def create_weights(self, layer, output_partition_sizes, *args, **kwargs):
        result = original_create(self, layer, output_partition_sizes, *args, **kwargs)
        if _UNSLOTH_NVFP4_DROP_INPUT_SCALES and getattr(self, "use_a16", False) and not hasattr(layer, "input_global_scale"):
            # The W4A16 scheme registers no input_global_scale, yet the W4A4 checkpoint has one per layer.
            from vllm.model_executor.parameter import PerTensorScaleParameter
            weight_loader = kwargs.get("weight_loader", args[2] if len(args) > 2 else None)
            layer.register_parameter("input_global_scale", PerTensorScaleParameter(
                data = torch.empty(len(output_partition_sizes), dtype = torch.float32), weight_loader = weight_loader,
            ))
            layer._unsloth_drop_input_global_scale = True
        return result

    @functools.wraps(original)
    def process_weights_after_loading(self, layer):
        if getattr(layer, "_unsloth_drop_input_global_scale", False):
            del layer.input_global_scale
            layer._unsloth_drop_input_global_scale = False
        keep = None
        if _UNSLOTH_KEEP_NVFP4_CT_WEIGHTS:
            # Copies: a kernel may swizzle or repack its tensors in place. weight_global_scale is still the
            # per-partition compressed-tensors value here (vLLM inverts it below).
            loaded = tuple(
                getattr(layer, name).data
                for name in ("weight_packed", "weight_scale", "weight_global_scale")
            )
            keep = tuple(tensor.clone() for tensor in loaded)
        result = original(self, layer)
        if keep is not None:
            layer._unsloth_nvfp4_ct = _nvfp4_ct_share_unchanged(loaded, keep)
        return result

    process_weights_after_loading._unsloth_keeps_ct_weights = True
    CompressedTensorsW4A4Fp4.create_weights = create_weights
    CompressedTensorsW4A4Fp4.process_weights_after_loading = process_weights_after_loading
    return True
pass


_UNSLOTH_NVFP4_CT_SHARED_BYTES = 0


def _nvfp4_ct_share_unchanged(loaded, copies):
    """Keep a loaded tensor vLLM's conversion left byte-identical (e.g. CuTe-DSL W4A16 weight_packed on SM100) instead
    of its copy; rewritten ones keep the copy. UNSLOTH_VLLM_NVFP4_SHARE_UNCHANGED=0 keeps every copy."""
    global _UNSLOTH_NVFP4_CT_SHARED_BYTES
    if os.environ.get("UNSLOTH_VLLM_NVFP4_SHARE_UNCHANGED", "1") == "0":
        return copies
    kept = []
    for tensor, cloned in zip(loaded, copies):
        same = (
            tensor.shape == cloned.shape and tensor.dtype == cloned.dtype and tensor.device == cloned.device
            and torch.equal(tensor.reshape(-1).view(torch.uint8), cloned.reshape(-1).view(torch.uint8))
        )
        if same:
            _UNSLOTH_NVFP4_CT_SHARED_BYTES += cloned.numel() * cloned.element_size()
        kept.append(tensor if same else cloned)
    return tuple(kept)
pass


def _nvfp4_ct_state_dict(proj, prefix, kk, slice_weights, state_dict, quant_state_dict):
    """compressed-tensors tensors of one HF projection out of a vLLM NVFP4 layer (views of the kept copy)."""
    packed, scale, global_scale = proj._unsloth_nvfp4_ct
    output_sizes = getattr(proj, "output_sizes", None)
    if slice_weights and output_sizes is not None:
        offsets = np.cumsum([0] + list(output_sizes))
        lo, hi = int(offsets[kk]), int(offsets[kk + 1])
    else:
        lo, hi = 0, packed.shape[0]
    # One global scale per fused partition (q, k, v / gate, up); a single-partition layer has one.
    g = kk if (slice_weights and global_scale.numel() > 1) else 0
    tensors = {
        ".weight_packed": packed[lo:hi],
        ".weight_scale": scale[lo:hi],
        ".weight_global_scale": global_scale.reshape(-1)[g : g + 1],
    }
    bias = getattr(proj, "bias", None)
    if bias is not None:
        tensors[".bias"] = bias[lo:hi] if slice_weights else bias
    for suffix, tensor in tensors.items():
        state_dict[prefix + suffix] = tensor
        quant_state_dict[prefix + suffix] = tensor
pass


def _nvfp4_ct_scheme(config):
    """The checkpoint's NVFP4 QuantizationScheme, attached to rebuilt layers so Unsloth's W4A16 route runs."""
    groups = _ct_nvfp4_groups(config)
    if not groups:
        return None
    group = dict(next(iter(groups.values())))
    try:
        from compressed_tensors.quantization import QuantizationScheme
        fields = getattr(QuantizationScheme, "model_fields", {}) or {}
        return QuantizationScheme(**{k: v for k, v in group.items() if not fields or k in fields})
    except Exception:
        from types import SimpleNamespace
        weights = group.get("weights", None) or {}
        return SimpleNamespace(
            targets = group.get("targets", None),
            weights = SimpleNamespace(**weights),
            input_activations = group.get("input_activations", None),
            output_activations = group.get("output_activations", None),
            format = group.get("format", None),
        )
pass


def _set_nvfp4_ct_linear(new_model, layer_name, quant_state_dict, scheme):
    """Rebuild one NVFP4 projection as compressed-tensors leaves it: an nn.Linear without `weight`, holding
    weight_packed / weight_scale / weight_global_scale (the vLLM-side tensors, not copies)."""
    packed = quant_state_dict[f"{layer_name}.weight_packed"]
    bias = quant_state_dict.get(f"{layer_name}.bias", None)
    layer = torch.nn.Linear(0, 0, bias = bias is not None, device = "meta")
    del layer._parameters["weight"]
    layer.in_features = packed.shape[1] * 2
    layer.out_features = packed.shape[0]
    for name in ("weight_packed", "weight_scale", "weight_global_scale"):
        value = getattr(quant_state_dict[f"{layer_name}.{name}"], "data", quant_state_dict[f"{layer_name}.{name}"])
        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad = False))
    if bias is not None:
        layer.bias = torch.nn.Parameter(getattr(bias, "data", bias), requires_grad = False)
    layer.quantization_scheme = scheme
    try:
        from compressed_tensors.quantization import QuantizationStatus
        layer.quantization_status = QuantizationStatus.COMPRESSED
    except Exception:
        from types import SimpleNamespace
        layer.quantization_status = SimpleNamespace(value = "compressed")
    parent_name, _, attr = layer_name.rpartition(".")
    setattr(new_model.get_submodule(parent_name) if parent_name else new_model, attr, layer)
pass


# Idempotency flag so the piecewise-compile fix is only installed once per process.
_UNSLOTH_VLLM_DECOMPOSE_SIZE_FIX_INSTALLED = False


def _install_vllm_decompose_size_nodes_fix():
    """Patch vLLM's `_decompose_size_nodes` so `compilation_config=3` (piecewise
    CUDA graphs) survives with a LoRA adapter on vLLM >= 0.19.

    vLLM >= 0.19 ships a piecewise graph-partition pass (`_decompose_size_nodes`
    in `vllm/compilation/backends.py`, introduced by vllm-project/vllm#36038) that
    replaces every `x.size()` / `x.size(dim)` FX node with per-dim `sym_size.int`
    calls before the graph is split at attention boundaries. Its rewrite loop only
    rewires users where the size node is a *direct positional arg*
    (`if arg is node`). But vLLM's own LoRA punica wrapper produces
    `token_lora_mapping[:token_nums]` / `token_indices_sorted_by_lora_ids[:token_nums]`
    (see `vllm/lora/ops/triton_ops/lora_kernel_metadata.py::meta_args`, with
    `token_nums = x.size(0)`), which Dynamo traces as
    `getitem(tensor, slice(None, size_1, None))` -- the size node is nested *inside*
    a `slice(...)` object, so the pass never rewires it and
    `graph.graph.erase_node(node)` raises

        RuntimeError: Tried to erase Node size_1 but it still had 2 users in the
        graph: {getitem_3: None, getitem_4: None}!

    This is a stock-vLLM bug (both the pass and the LoRA slicing are stock vLLM);
    the fix here matches upstream vllm-project/vllm#42543. Both `size()` (tuple) and
    `size(dim)` (scalar) nodes are handled, and references nested inside `slice`,
    `tuple`, `list` and kwargs are correctly rewired before the node is erased.

    Returns True if the (fixed) pass is installed, so the caller can keep
    `compilation_config=3`. Returns False if vLLM has no such pass (older vLLM, or a
    future vLLM that removed/renamed it) so the caller can fall back to
    `compilation_config=2`.
    """
    global _UNSLOTH_VLLM_DECOMPOSE_SIZE_FIX_INSTALLED
    if _UNSLOTH_VLLM_DECOMPOSE_SIZE_FIX_INSTALLED:
        return True

    try:
        import operator
        import torch.fx as fx
        import vllm.compilation.backends as _vllm_backends
    except Exception:
        return False

    if not hasattr(_vllm_backends, "_decompose_size_nodes"):
        # This vLLM does not ship the piecewise size-decompose pass; nothing to fix.
        return False

    def _replace_size_in_slice(s, node, dims):
        # A slice bound must be a scalar: the token count is the unique SymInt dim if exactly one exists, else dims[0]; matches upstream vllm ref 42543.
        def _sub(bound):
            if isinstance(bound, fx.Node) and bound is node:
                sym_dims = [d for d in dims if isinstance(d, fx.Node)]
                if len(sym_dims) == 1:
                    return sym_dims[0]
                return dims[0]
            return bound
        new_start, new_stop, new_step = _sub(s.start), _sub(s.stop), _sub(s.step)
        if new_start is not s.start or new_stop is not s.stop or new_step is not s.step:
            return slice(new_start, new_stop, new_step)
        return s

    def _replace_size_in_args(args, node, dims):
        # `node` expands per-dim in args, tuples and lists; slice bounds get one scalar dim.
        result = []
        for arg in args:
            if isinstance(arg, fx.Node) and arg is node:
                result.extend(dims)
            elif isinstance(arg, slice):
                result.append(_replace_size_in_slice(arg, node, dims))
            elif isinstance(arg, (tuple, list)):
                inner = _replace_size_in_args(arg, node, dims)
                result.append(type(arg)(inner))
            else:
                result.append(arg)
        return result

    def _patched_decompose_size_nodes(graph):
        size_nodes = list(graph.graph.find_nodes(op="call_method", target="size"))

        for node in size_nodes:
            tensor_node = node.args[0]
            ev = tensor_node.meta.get("example_value")
            assert ev is not None, (
                f"Tensor node '{tensor_node.name}' has no example_value metadata. "
                f"Cannot decompose size node '{node.name}'."
            )

            # ---- Scalar case: x.size(dim) -> single SymInt / literal int -------
            # Covers the LoRA punica token_lora_mapping[:x.size(0)] case; dim may be positional or a kwarg (x.size(dim=0)) and must still take the scalar path.
            dim = node.args[1] if len(node.args) >= 2 else node.kwargs.get("dim")
            if dim is not None:
                ndim = ev.dim()
                norm_dim = dim + ndim if isinstance(dim, int) and dim < 0 else dim
                dim_val = ev.shape[norm_dim] if isinstance(norm_dim, int) else None

                if isinstance(dim_val, int) and not isinstance(dim_val, torch.SymInt):
                    # Static dim: replace every use, including inside slice/tuple/list/kwargs, with the literal int; fx recurses for us.
                    node.replace_all_uses_with(dim_val)
                else:
                    with graph.graph.inserting_after(tensor_node):
                        dn = graph.graph.call_function(
                            torch.ops.aten.sym_size.int, args=(tensor_node, norm_dim)
                        )
                    if dim_val is not None:
                        dn.meta["example_value"] = dim_val
                    # replace_all_uses_with recurses into slice/tuple/list/kwargs (verified), so slice(None, size, None) is rewired correctly.
                    node.replace_all_uses_with(dn)
                graph.graph.erase_node(node)
                continue

            # ---- Tuple case: x.size() -> torch.Size([...]) --------------------
            dims = []
            with graph.graph.inserting_after(tensor_node):
                for i in range(ev.dim()):
                    dim_val = ev.shape[i]
                    if isinstance(dim_val, torch.SymInt):
                        dn = graph.graph.call_function(
                            torch.ops.aten.sym_size.int, args=(tensor_node, i)
                        )
                        dn.meta["example_value"] = dim_val
                        dims.append(dn)
                    elif isinstance(dim_val, int):
                        dims.append(dim_val)
                    else:
                        raise AssertionError(
                            f"dim_val is either torch.SymInt or int, "
                            f"got {type(dim_val)} for dim {i} of '{node.name}'"
                        )

            # Worklist: erase getitem leaves now, tuple nodes last so children go first.
            worklist = [(node, dims)]
            to_erase = []
            while worklist:
                n, ds = worklist.pop()
                for user in list(n.users):
                    if (
                        user.op == "call_function"
                        and user.target is operator.getitem
                        and len(user.args) == 2
                        and user.args[0] is n
                    ):
                        index = user.args[1]
                        if isinstance(index, int):
                            user.replace_all_uses_with(ds[index])
                            graph.graph.erase_node(user)
                            continue
                        if isinstance(index, slice):
                            worklist.append((user, ds[index]))
                            continue

                    # Size nodes in args expand per-dim; size-node kwargs take full dims tuple.
                    user.args = tuple(_replace_size_in_args(user.args, n, ds))
                    if user.kwargs:
                        user.kwargs = {
                            k: (
                                tuple(ds)
                                if v is n
                                else _replace_size_in_args((v,), n, ds)[0]
                                if isinstance(v, (slice, tuple, list))
                                else v
                            )
                            for k, v in user.kwargs.items()
                        }
                to_erase.append(n)

            for n in reversed(to_erase):
                graph.graph.erase_node(n)

    try:
        _vllm_backends._decompose_size_nodes = _patched_decompose_size_nodes
    except Exception:
        return False

    _UNSLOTH_VLLM_DECOMPOSE_SIZE_FIX_INSTALLED = True
    return True


# Where `-L` reaches on Linux; /usr/local/cuda/compat is deliberately NOT among them upstream, which is why the check below is necessary.
_FLASHINFER_LINK_DIRS = (
    "/usr/local/cuda/lib64",
    "/usr/local/cuda/lib64/stubs",
)

# Windows links cuda.lib from the toolkit, not a driver stub, and searches LIB rather than LIBRARY_PATH.
_FLASHINFER_LINK_DIRS_WINDOWS_SUBDIRS = (
    os.path.join("lib", "x64"),
    os.path.join("lib", "Win32"),
)

# The only two -L dirs FlashInfer emits, verbatim from its generated build.ninja: -L$cuda_home/lib64 and -L$cuda_home/lib64/stubs.
_CUDA_ROOT_LIB_SUBDIRS = (
    "lib64",
    os.path.join("lib64", "stubs"),
)


def _multiarch_linker_dirs() -> "Tuple[str, ...]":
    """`<base>/<triplet>` for this machine, e.g. /usr/lib/x86_64-linux-gnu.

    On Debian/Ubuntu the NVIDIA driver's unversioned `libcuda.so` lives in the
    multiarch directory and nowhere else, and ld's built-in SEARCH_DIRs list
    it, so `c++ ... -lcuda` links there with no -L at all. The fallback below
    is what runs when ld cannot be consulted -- no binutils in the image, or an
    `ld` that is really lld, which has no built-in linker script and so prints
    no SEARCH_DIR at all -- and omitting the one directory that actually holds
    the stub would answer False on a machine that links fine. That is the false
    negative this whole check exists to avoid.

    Both the interpreter's own MULTIARCH triplet (set on Debian/Ubuntu, absent
    on manylinux and conda builds) and a triplet derived from the machine are
    tried, so aarch64 hosts -- Jetson, GH200 -- are covered too.
    """
    if not sys.platform.startswith("linux"): return ()
    import platform
    import sysconfig
    machine = platform.machine() or ""
    triplets = []
    for triplet in (sysconfig.get_config_var("MULTIARCH") or "",
                    (machine + "-linux-gnu") if machine else ""):
        if triplet and "/" not in triplet and triplet not in triplets:
            triplets.append(triplet)
    return tuple(
        base + "/" + triplet
        for base in ("/usr/lib", "/lib", "/usr/local/lib")
        for triplet in triplets
    )


# Fallback if ld --verbose fails: generous: a missing dir costs FlashInfer, an extra one nothing;
# multiarch first: on the most common CUDA platform they alone hold unversioned libcuda.so.
_FALLBACK_LINKER_DIRS = _multiarch_linker_dirs() + (
    "/usr/lib",
    "/lib",
    "/usr/lib64",
    "/lib64",
    "/usr/local/lib",
    "/usr/local/lib64",
)


def _cuda_roots_from_nvcc() -> "Tuple[str, ...]":
    """The CUDA root FlashInfer infers with neither CUDA_HOME nor CUDA_PATH set.

    flashinfer/jit/cpp_ext.py get_cuda_path() resolves CUDA_HOME, CUDA_PATH,
    `dirname(dirname(which nvcc))`, then /usr/local/cuda. Without that third
    case a toolkit outside /usr/local/cuda (/opt/cuda, a conda prefix) has its
    stubs directory missed and FlashInfer is disabled on a machine that links.

    Both the literal and the symlink-resolved grandparent are returned:
    FlashInfer does not resolve symlinks, but a /usr/bin/nvcc shim pointing
    into the real toolkit would otherwise reintroduce the same false negative.
    """
    nvcc = shutil.which("nvcc")
    if not nvcc: return ()
    roots = []
    for path in (nvcc, os.path.realpath(nvcc)):
        root = os.path.dirname(os.path.dirname(path))
        if root and root not in roots: roots.append(root)
    return tuple(roots)


@functools.cache
def _linker_default_dirs() -> "Tuple[str, ...]":
    """The directories `ld` searches with no -L at all.

    The NVIDIA driver installer creates the unversioned `libcuda.so` symlink in
    a default directory (/usr/lib/x86_64-linux-gnu on Debian/Ubuntu), so
    `c++ ... -lcuda` often succeeds with no toolkit stubs directory in sight.
    Ignoring these paths would make those machines false negatives.

    `ld --verbose` prints the built-in linker script, whose SEARCH_DIR entries
    are exactly that list; the leading `=` is the sysroot placeholder, empty
    for a native link.
    """
    import subprocess
    try:
        out = subprocess.run(
            ["ld", "--verbose"],
            capture_output = True, text = True, timeout = 20,
        ).stdout
    except Exception:
        out = ""
    dirs = [d.replace("=", "", 1) if d.startswith("=") else d
            for d in re.findall(r'SEARCH_DIR\("([^"]*)"\)', out)]
    # On a parse failure fall back rather than silently narrowing the search.
    return tuple(dirs) if dirs else _FALLBACK_LINKER_DIRS


def _can_link_libcuda() -> bool:
    """Can a FlashInfer JIT build actually LINK, not merely compile?

    nvcc and ninja being present only covers the compile. The link passes
    `-lcuda` on Linux and so needs the driver STUB `libcuda.so`, not the
    runtime `libcuda.so.1` that every machine with a driver has.

    Container images routinely ship the runtime and omit the stub. Observed on
    Kaggle: every check above passes, each .cu file compiles cleanly, and the
    final step dies on

        /usr/bin/ld: cannot find -lcuda

    surfacing as `RuntimeError: Ninja build failed` after minutes of nvcc work.
    No env var avoids it: disabling the FlashInfer SAMPLER just moves the build
    to the attention kernels, and vLLM has no prefill-specific opt-out.

    Platform scope matters. The `-lcuda`/`libcuda.so` mechanism is Linux-only;
    on Windows the link resolves `cuda.lib` and searches LIB, so probing for
    `libcuda.so` there would disable FlashInfer on a platform where it works.
    Where the link cannot be checked positively, return True rather than claim
    it will fail, keeping behaviour as before this check existed.
    """
    if sys.platform.startswith("win"):
        search = [d for d in os.environ.get("LIB", "").split(os.pathsep) if d]
        for var in ("CUDA_PATH", "CUDA_HOME"):
            root = os.environ.get(var, "")
            if root:
                search += [os.path.join(root, sub)
                           for sub in _FLASHINFER_LINK_DIRS_WINDOWS_SUBDIRS]
        if not search:
            # Nothing to go on. Stay out of the way rather than guess.
            return True
        return any(os.path.exists(os.path.join(d, "cuda.lib")) for d in search)

    if not sys.platform.startswith("linux"):
        # macOS and anything else: CUDA is not in play, so a negative would be an invention rather than an observation.
        return True

    search = list(_FLASHINFER_LINK_DIRS)
    roots = [os.environ.get(var, "") for var in ("CUDA_HOME", "CUDA_PATH")]
    # Neither CUDA_HOME nor CUDA_PATH set is the common case; FlashInfer then infers the root from nvcc rather than assuming /usr/local/cuda.
    roots += list(_cuda_roots_from_nvcc())
    for root in roots:
        if not root: continue
        search += [os.path.join(root, sub) for sub in _CUDA_ROOT_LIB_SUBDIRS]
    # LIBRARY_PATH is what the linker consults beyond its defaults, so a stub already supplied there counts.
    search += [d for d in os.environ.get("LIBRARY_PATH", "").split(os.pathsep) if d]
    # The defaults themselves hold the driver's own unversioned libcuda.so on a normal bare-metal install.
    search += list(_linker_default_dirs())
    return any(os.path.exists(os.path.join(d, "libcuda.so")) for d in search)

def _clear_flashinfer_env_on_hip():
    # ROCm/NPU: no FlashInfer; clears forced env vars even without package; True skips setup.
    if not is_hip() and DEVICE_TYPE != "npu":
        return False
    _fi_forced = False
    for _fi_env in ("VLLM_USE_FLASHINFER_SAMPLER", "VLLM_ATTENTION_BACKEND"):
        if os.environ.get(_fi_env, "") in ("1", "FLASHINFER"):
            del os.environ[_fi_env]
            _fi_forced = True
    if _fi_forced or importlib.util.find_spec("flashinfer"):
        _platform = "Ascend NPU" if DEVICE_TYPE == "npu" else "AMD ROCm"
        logger.info(f"Unsloth: FlashInfer skipped on {_platform} (requires CUDA nvcc). Using vLLM built-in attention.")
    return True


# Sentinel for 'was not in sys.modules', distinct from a real None entry (another library's own import block) that the unblock must restore, not delete.
_UNSLOTH_FLASHINFER_ABSENT = object()

# What `_block_flashinfer_import` evicted from sys.modules, keyed by module name.
_UNSLOTH_BLOCKED_FLASHINFER_MODULES = {}

# Set by the pre-flight, read at engine-arg build: sys.modules block misses the EngineCore child
# (spawned after CUDA init); VLLM_ATTENTION_BACKEND, removed in 0.13.0, stays in the pickled arg.
_UNSLOTH_FLASHINFER_UNUSABLE = False
# Engines still importing FlashInfer lazily; a failed load or dry run must not lift the block.
_UNSLOTH_FLASHINFER_BLOCK_OWNERS = 0


def _reset_vllm_flashinfer_probes():
    """Drop vLLM's cached FlashInfer probes so they see the current block state.

    vllm/utils/flashinfer.py wraps has_flashinfer() in functools.cache and calls it at
    import time (`if has_flashinfer():` at module level), which happens long before the
    block below, since Unsloth imports vLLM first. On a host whose nvcc is on PATH but
    whose ninja or libcuda.so is missing, that cached True survives the block, so
    kernel_warmup() still takes `has_flashinfer() and has_device_capability(90)` on
    sm90+ and runs the unguarded `from flashinfer.autotuner import ...`, which the
    None entry turns into `No module named 'flashinfer.autotuner'`.
    """
    fi_utils = sys.modules.get("vllm.utils.flashinfer")
    if fi_utils is None: return
    try:
        for _value in list(vars(fi_utils).values()):
            if getattr(_value, "__module__", None) != fi_utils.__name__: continue
            _cache_clear = getattr(_value, "cache_clear", None)
            if callable(_cache_clear): _cache_clear()
    except Exception:
        pass


def _native_gemma_rmsnorm(x, weight, eps = 1e-6, out = None, enable_pdl = None):
    """flashinfer.norm.gemma_rmsnorm: x / rms(x) * (1 + weight) in fp32."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim = True) + eps)
    y = (y * (1.0 + weight.float())).to(x.dtype)
    if out is None: return y
    out.copy_(y)
    return out


def _native_gemma_fused_add_rmsnorm(input, residual, weight, eps = 1e-6, enable_pdl = None):
    """In place, like FlashInfer: residual += input; input = norm(fp32 sum)."""
    total = input.float() + residual.float()
    residual.copy_(total)
    y = total * torch.rsqrt(total.pow(2).mean(-1, keepdim = True) + eps)
    input.copy_(y * (1.0 + weight.float()))


def _flashinfer_norm_fallback_module():
    """Stand-in `flashinfer.norm` with only the Gemma RMSNorms: vLLM >= 0.34's NVIDIA Qwen3.5 / MiniMax-M3 norm
    imports them unguarded, and FlashInfer's own would JIT build without the nvcc / ninja / libcuda.so the block is for."""
    module = types.ModuleType("flashinfer.norm")
    module.__spec__ = importlib.machinery.ModuleSpec("flashinfer.norm", loader = None)
    module.__doc__ = "Unsloth: PyTorch Gemma RMSNorm used while FlashInfer is blocked."
    module.gemma_rmsnorm = _native_gemma_rmsnorm
    module.gemma_fused_add_rmsnorm = _native_gemma_fused_add_rmsnorm
    module._unsloth_flashinfer_fallback = True
    return module


def _is_flashinfer_fallback(module):
    return getattr(module, "_unsloth_flashinfer_fallback", False) is True


def _block_flashinfer_import():
    """Hide FlashInfer from vLLM by making `import flashinfer` fail.

    Clearing VLLM_ATTENTION_BACKEND / VLLM_USE_FLASHINFER_SAMPLER is not enough on its
    own: vLLM picks FlashInfer from its own default backend list on sm_100/sm_120, and
    VLLM_ATTENTION_BACKEND was dropped in vLLM 0.13.0 so deleting it steers nothing
    there. vLLM's probe is a find_spec call and its selection sits in a try/except, so
    a `None` entry in sys.modules (the documented "this module fails to import" marker)
    is what actually makes `get_attn_backend_cls` fall through to FLASH_ATTN.

    `flashinfer.norm` alone resolves to `_flashinfer_norm_fallback_module`; find_spec("flashinfer") stays None.
    """
    try:
        for _name in list(sys.modules):
            if _name == "flashinfer" or _name.startswith("flashinfer."):
                if not _is_flashinfer_fallback(sys.modules[_name]):
                    _UNSLOTH_BLOCKED_FLASHINFER_MODULES.setdefault(_name, sys.modules[_name])
                del sys.modules[_name]
        _UNSLOTH_BLOCKED_FLASHINFER_MODULES.setdefault("flashinfer", _UNSLOTH_FLASHINFER_ABSENT)
        sys.modules["flashinfer"] = None
        # A cached submodule is returned without importing its parent, so this resolves despite the None above.
        sys.modules["flashinfer.norm"] = _flashinfer_norm_fallback_module()
    except Exception:
        pass
    _reset_vllm_flashinfer_probes()


def _config_uses_mla(config) -> bool:
    """Whether vLLM will take its MLA attention path for this model.

    Under MLA the backend priority list in platforms/cuda.py contains only MLA backends
    (FLASHMLA, FLASHINFER_MLA, TRITON_MLA, CUTLASS_MLA, ...), and the base
    validate_configuration rejects any backend whose is_mla() disagrees with use_mla with
    "MLA not supported". Since an explicit backend is a hard requirement, pinning the
    non-MLA FLASH_ATTN on DeepSeek-V2/V3 would turn a working run into a startup error.

    `kv_lora_rank` is the signal vLLM itself keys on, and VLLM_MLA_DISABLE turns the whole
    path off. Anything unreadable is treated as MLA, because the only cost of a false
    positive is that vLLM picks its own backend, which is what it would do anyway."""
    try:
        if os.environ.get("VLLM_MLA_DISABLE", "0") not in ("0", ""):
            return False
        text_config = getattr(config, "text_config", None) or config
        if getattr(text_config, "kv_lora_rank", None) is not None:
            return True
        return getattr(config, "kv_lora_rank", None) is not None
    except Exception:
        return True


def _flash_attn_is_selectable() -> bool:
    """Whether pinning FLASH_ATTN is safe on this device.

    vLLM's FlashAttention backend declares supports_compute_capability() >= (8, 0), and an
    explicitly selected backend is a hard requirement: platforms/cuda.py raises rather than
    falling back. Pre-Ampere CUDA (T4 7.5, V100 7.0), ROCm and XPU must therefore be left to
    choose for themselves."""
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        if getattr(torch.version, "hip", None):
            return False
        major, minor = torch.cuda.get_device_capability(get_target_device())
        return (major, minor) >= (8, 0)
    except Exception:
        # Unknown device: do not impose a hard pin we cannot justify.
        return False


def _flash_attn_takes_kv_cache_dtype(kv_cache_dtype) -> bool:
    # vLLM's own check: FA takes FP8 KV only through FA3 on sm_90 or FA4 on sm_100, never sm_89 / sm_12x.
    try:
        from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
        return bool(FlashAttentionBackend.supports_kv_cache_dtype(kv_cache_dtype))
    except Exception:
        return False


def _fp8_kv_flashinfer_free_backend(kv_cache_dtype = "fp8"):
    # FlashInfer-free pin for an FP8 KV cache; TRITON_ATTN reads FP8 KV from sm_89, nothing below does (None).
    if not _flash_attn_is_selectable():
        return None
    try:
        import torch
        if tuple(torch.cuda.get_device_capability(get_target_device())) < (8, 9):
            return None
    except Exception:
        return None
    return "FLASH_ATTN" if _flash_attn_takes_kv_cache_dtype(kv_cache_dtype) else "TRITON_ATTN"


def _unblock_flashinfer_import():
    """Undo `_block_flashinfer_import`, restoring sys.modules to what it held before.

    The block is process wide and permanent, and it hides the package from find_spec
    too, so without this a session that installs nvcc/ninja after a failed probe could
    never be re-probed and would never get FlashInfer back.
    """
    if not _UNSLOTH_BLOCKED_FLASHINFER_MODULES: return
    try:
        if sys.modules.get("flashinfer", False) is None:
            del sys.modules["flashinfer"]
        if _is_flashinfer_fallback(sys.modules.get("flashinfer.norm")):
            del sys.modules["flashinfer.norm"]
        for _name, _module in _UNSLOTH_BLOCKED_FLASHINFER_MODULES.items():
            if _module is not _UNSLOTH_FLASHINFER_ABSENT and _name not in sys.modules:
                sys.modules[_name] = _module
        _UNSLOTH_BLOCKED_FLASHINFER_MODULES.clear()
    except Exception:
        pass
    _reset_vllm_flashinfer_probes()


# Allocator config env vars: PYTORCH_CUDA_ALLOC_CONF (legacy NVIDIA), PYTORCH_HIP_ALLOC_CONF (legacy AMD/ROCm),
# PYTORCH_ALLOC_CONF (unified, torch 2.10+); check all three on every platform.
_ALLOC_CONF_ENV_VARS = (
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
)

# CuMemAllocator (standby / sleep mode) refuses to start with expandable segments: both patched and
# upstream raise a deterministic AssertionError, a configuration failure, never OOM; match the full
# phrases, since real OOM text also mentions expandable_segments.
_EXPANDABLE_SEGMENTS_MARKERS = (
    # unsloth_zoo.vllm_utils.patch_vllm_enable_sleep_mode
    "not supported with expandable segments",
    "not supported with expandable_segments",
    # vllm/device_allocator/cumem.py
    "expandable segments are not compatible",
    "expandable_segments are not compatible",
)

# vLLM asserts free VRAM went down during profiling (gpu_worker.py, xpu_worker.py); another tenant freeing memory makes
# it rise, a transient race not OOM; match only the opening phrase, checked before OOM markers since the text quotes
# free memory twice.
_MEMORY_PROFILING_RACE_MARKERS = (
    "error in memory profiling",
)

# The race clears on its own, so repeating the identical load is the whole remedy; there is nothing to tune between attempts.
_MEMORY_PROFILING_RACE_MAX_TRIALS = 3

# Genuine OOM signatures; kept specific because bare alloc or memory also matches allocator config errors like PYTORCH_CUDA_ALLOC_CONF and mislabels them.
_OUT_OF_MEMORY_MARKERS = (
    "out of memory",
    "outofmemoryerror",
    "insufficient memory",
    "not enough memory",
    "no available memory",
    # Kept: the real startup shortfall in v1/worker/utils.py only says free memory is below desired GPU memory utilization; the race is excluded by name below.
    "free memory",
    "available kv cache memory",
    "kv cache is needed",
    "std::bad_alloc",
    "bad_alloc",
    "failed to allocate",
    "allocation failed",
    "cudaerrormemoryallocation",
    "hiperroroutofmemory",
    "cannot allocate memory",
    "unable to allocate",
)


# ReplaySSM (vllm-project/vllm ref 48018): Mamba2 writes state back once per window; on by default where it qualifies,
# UNSLOTH_VLLM_REPLAYSSM=0 turns it off; only NemotronH declares SupportsReplaySSM, yet all Mamba2 hybrids use
# MambaMixer2; tuple is (vLLM module, class, hf_config n_groups field).
_REPLAYSSM_MAMBA2_MODELS = {
    "falcon_h1": ("falcon_h1", "FalconH1ForCausalLM", "mamba_n_groups"),
    "granitemoehybrid": ("granitemoehybrid", "GraniteMoeHybridForCausalLM", "mamba_n_groups"),
    "zamba2": ("zamba2", "Zamba2ForCausalLM", "mamba_ngroups"),
}
# Gated DeltaNet: backported by unsloth_zoo.vllm_gdn_replayssm, opt-in only (UNSLOTH_VLLM_REPLAYSSM=1).
_REPLAYSSM_GDN_MODEL_TYPES = (
    "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_next",
)
_REPLAYSSM_MODEL_TYPES = ("nemotron_h", *_REPLAYSSM_MAMBA2_MODELS, *_REPLAYSSM_GDN_MODEL_TYPES)


def _replayssm_ring_hooks(model_cls, n_groups_field):
    # The class-level state hooks size the hybrid KV page, so they must count the ring
    # the layers allocate (MambaMixer2.get_state_shape / get_state_dtype).
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateDtypeCalculator,
        MambaStateShapeCalculator,
    )
    shape_fn = model_cls.get_mamba_state_shape_from_config.__func__
    dtype_fn = model_cls.get_mamba_state_dtype_from_config.__func__

    def get_mamba_state_shape_from_config(cls, vllm_config):
        shapes = shape_fn(cls, vllm_config)
        cache_config = vllm_config.cache_config
        if not getattr(cache_config, "use_replayssm", False) or len(shapes) != 2:
            return shapes
        return MambaStateShapeCalculator.append_replayssm_ring(
            base_shapes = shapes,
            n_groups = getattr(vllm_config.model_config.hf_config, n_groups_field),
            tp_world_size = vllm_config.parallel_config.tensor_parallel_size,
            logical_window = cache_config.replayssm_buffer_len,
            backend = vllm_config.mamba_config.backend,
        )

    def get_mamba_state_dtype_from_config(cls, vllm_config):
        dtypes = dtype_fn(cls, vllm_config)
        if not getattr(vllm_config.cache_config, "use_replayssm", False) or len(dtypes) != 2:
            return dtypes
        return MambaStateDtypeCalculator.append_replayssm_ring(dtypes, vllm_config.model_config.dtype)

    model_cls.get_mamba_state_shape_from_config = classmethod(get_mamba_state_shape_from_config)
    model_cls.get_mamba_state_dtype_from_config = classmethod(get_mamba_state_dtype_from_config)


def _widen_vllm_replayssm_capability(class_names):
    # ModelConfig, not the model class: vLLM reads the capability from a subprocess-cached registry entry.
    try:
        from vllm.config.model import ModelConfig
    except Exception:
        return False
    capability = ModelConfig.__dict__.get("supports_replayssm")
    if not isinstance(capability, property):
        return False
    archs = getattr(ModelConfig, "_unsloth_replayssm_archs", None)
    if archs is None:
        archs = set()
        native = capability.fget

        def supports_replayssm(self):
            return native(self) or self.architecture in archs

        ModelConfig.supports_replayssm = property(supports_replayssm)
        ModelConfig._unsloth_replayssm_archs = archs
    archs.update(class_names)
    return True


def _patch_vllm_replayssm_mamba2(model_type):
    module_name, class_name, n_groups_field = _REPLAYSSM_MAMBA2_MODELS[model_type]
    try:
        import importlib
        from vllm.config.model import ModelConfig
        from vllm.model_executor.layers.mamba.mamba_utils import (
            MambaStateDtypeCalculator,
            MambaStateShapeCalculator,
        )
        model_cls = getattr(importlib.import_module(f"vllm.model_executor.models.{module_name}"), class_name)
    except Exception:
        return False
    if not (
        isinstance(ModelConfig.__dict__.get("supports_replayssm"), property)
        and hasattr(MambaStateShapeCalculator, "append_replayssm_ring")
        and hasattr(MambaStateDtypeCalculator, "append_replayssm_ring")
        and hasattr(model_cls, "get_mamba_state_shape_from_config")
        and hasattr(model_cls, "get_mamba_state_dtype_from_config")
    ):
        return False
    if not getattr(model_cls, "_unsloth_replayssm_ring", False):
        _replayssm_ring_hooks(model_cls, n_groups_field)
        model_cls._unsloth_replayssm_ring = True
    return _widen_vllm_replayssm_capability((class_name,))


def _patch_vllm_replayssm_gdn():
    from .vllm_gdn_replayssm import GDN_REPLAYSSM_ARCHITECTURES, patch_vllm_gdn_replayssm
    if not patch_vllm_gdn_replayssm():
        return False
    return _widen_vllm_replayssm_capability(GDN_REPLAYSSM_ARCHITECTURES)


def _normalize_speculative_keys(config):
    # Same as vLLM create_speculative_config: dashes become underscores; a later spelling wins.
    return {str(key).replace("-", "_"): value for key, value in config.items()}


def _vllm_suffix_decoding_config():
    # UNSLOTH_VLLM_SUFFIX_DECODING=1, or a JSON object of extra speculative_config keys
    # (e.g. {"num_speculative_tokens": 16}). None when unset; raises when vLLM cannot run it.
    value = os.environ.get("UNSLOTH_VLLM_SUFFIX_DECODING", "").strip()
    if value.lower() in ("", "0", "false", "off", "no"):
        return None
    extra = {}
    if value.startswith("{"):
        try:
            extra = json.loads(value)
        except ValueError as error:
            raise ValueError(f"Unsloth: UNSLOTH_VLLM_SUFFIX_DECODING is not valid JSON: {error}")
        if not isinstance(extra, dict):
            raise ValueError("Unsloth: UNSLOTH_VLLM_SUFFIX_DECODING must be 1 or a JSON object.")
    elif value.lower() not in ("1", "true", "on", "yes"):
        raise ValueError(f"Unsloth: UNSLOTH_VLLM_SUFFIX_DECODING={value!r} must be 1 or a JSON object.")

    _check_vllm_suffix_decoding("unset UNSLOTH_VLLM_SUFFIX_DECODING")
    return {**_normalize_speculative_keys(extra), "method": "suffix"}


def _vllm_speculative_methods():
    # Every method name vLLM's SpeculativeMethod Literal lists (it nests Literals); None when this vLLM has none.
    try:
        from typing import get_args
        from vllm.config.speculative import SpeculativeMethod
    except Exception:
        return None
    methods, stack = set(), [SpeculativeMethod]
    while stack:
        for arg in get_args(stack.pop()):
            if isinstance(arg, str): methods.add(arg)
            else: stack.append(arg)
    return frozenset(methods) or None


def _vllm_release():
    try:
        return tuple(Version(str(globals().get("vllm_version"))).release[:2])
    except Exception:
        return None


def _check_vllm_suffix_decoding(how_to_turn_off):
    installed = globals().get("vllm_version", "not installed")
    methods = _vllm_speculative_methods()
    if methods is None or "suffix" not in methods:
        raise RuntimeError(
            f"Unsloth: suffix decoding needs vLLM >= 0.11.1 (speculative method 'suffix'), but found "
            f"vLLM {installed}. Upgrade vLLM or {how_to_turn_off}."
        )
    # vLLM 0.34 ships its own suffix decoding; 0.11.1 to 0.33 run Arctic Inference's.
    release = _vllm_release()
    if (release is None or release < (0, 34)) and importlib.util.find_spec("arctic_inference") is None:
        raise RuntimeError(
            "Unsloth: suffix decoding needs the Arctic Inference package on this vLLM. Install it with "
            "`pip install arctic-inference` (vLLM suggests arctic-inference==0.1.1), or "
            f"{how_to_turn_off}."
        )


_SPECULATIVE_CONFIG_ENV = "UNSLOTH_VLLM_SPECULATIVE_CONFIG"

# Methods verified lossless with LoRA rollouts here: the target verifies every draft token, so samples follow the
# target distribution. Others (medusa, mlp_speculator, dflash, dspark, ngram_gpu, custom_class, plugin speculators)
# are refused rather than passed on unverified.
_SUPPORTED_SPECULATIVE_METHODS = frozenset(("eagle", "eagle3", "mtp", "ngram", "draft_model", "suffix"))
# synthetic' and 'fly' accept tokens the target rejects, so GRPO logprobs mismatch samples.
_LOSSLESS_REJECTION_SAMPLE_METHODS = frozenset(("standard", "block"))


def _vllm_speculative_config(speculative_config = None, training = True):
    # load_vllm(speculative_config = {...}), else UNSLOTH_VLLM_SPECULATIVE_CONFIG (a JSON object), else
    # UNSLOTH_VLLM_SUFFIX_DECODING. Returns a dict for vLLM's speculative_config or None; raises on a value vLLM cannot run.
    source = "speculative_config"
    if speculative_config is False:
        return None
    if speculative_config is None:
        value = os.environ.get(_SPECULATIVE_CONFIG_ENV, "").strip()
        if value.lower() in ("", "0", "false", "off", "no", "none"):
            return _vllm_suffix_decoding_config()
        source, speculative_config = _SPECULATIVE_CONFIG_ENV, value
    how_to_turn_off = f"unset {_SPECULATIVE_CONFIG_ENV}" if source == _SPECULATIVE_CONFIG_ENV \
        else "drop speculative_config"
    if isinstance(speculative_config, str):
        try:
            speculative_config = json.loads(speculative_config)
        except ValueError as error:
            raise ValueError(f"Unsloth: {source} is not valid JSON: {error}")
    if not isinstance(speculative_config, dict):
        raise ValueError(
            f"Unsloth: {source} must be a dict (or a JSON object), such as "
            '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4} or '
            '{"method": "eagle3", "model": "<draft repo>", "num_speculative_tokens": 3}.'
        )
    config = _normalize_speculative_keys(speculative_config)
    method = config.get("method", None)
    supported = sorted(_SUPPORTED_SPECULATIVE_METHODS)
    if method is None:
        # vLLM would infer the method from the draft name (incl. a Python proposer path); make it explicit instead.
        raise ValueError(f"Unsloth: {source} needs an explicit 'method', one of {supported}.")
    if not isinstance(method, str):
        raise ValueError(f"Unsloth: {source} 'method' must be a string, one of {supported}; got {method!r}.")
    if method not in _SUPPORTED_SPECULATIVE_METHODS:
        hint = " Use 'mtp'." if method.endswith("_mtp") else ""
        raise ValueError(
            f"Unsloth: {source} method {method!r} is not supported for Unsloth rollouts; use one of {supported}.{hint}"
        )
    installed = _vllm_speculative_methods()
    if installed is not None and method not in installed:
        raise ValueError(
            f"Unsloth: {source} method {method!r} is not one this vLLM "
            f"({globals().get('vllm_version', 'not installed')}) knows: {sorted(installed)}."
        )
    for key in ("model", "revision"):
        if config.get(key, None) is not None and not isinstance(config[key], str):
            raise ValueError(f"Unsloth: {source} '{key}' must be a string; got {config[key]!r}.")
    if method in ("eagle", "eagle3", "draft_model") and not config.get("model", None):
        raise ValueError(f"Unsloth: {source} method {method!r} needs the draft checkpoint as 'model'.")
    verifier = config.get("rejection_sample_method", "standard")
    if training and verifier not in _LOSSLESS_REJECTION_SAMPLE_METHODS:
        raise ValueError(
            f"Unsloth: {source} rejection_sample_method={verifier!r} is lossy: it emits draft tokens the target "
            "would reject, so RL rollouts would not follow the target's logprobs. Use 'standard' (default) or 'block'."
        )
    if os.environ.get("UNSLOTH_VLLM_SUFFIX_DECODING", "").strip().lower() not in ("", "0", "false", "off", "no"):
        print(f"Unsloth: {source} is set, so UNSLOTH_VLLM_SUFFIX_DECODING is ignored.")
    if method == "suffix":
        _check_vllm_suffix_decoding(how_to_turn_off)
    return config


_SECRET_KEY_PATTERN = re.compile(r"secret|token|passw|credential|api_?key|access_?key|auth|private", re.IGNORECASE)


def _redact_speculative_config(value, key = None):
    # Copy safe to print: values under credential-like keys (e.g. a tensorizer s3_secret_access_key) become '***'.
    if key is not None and _SECRET_KEY_PATTERN.search(str(key)) and key != "num_speculative_tokens":
        return "***"
    if isinstance(value, dict):
        return {k: _redact_speculative_config(v, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_redact_speculative_config(v) for v in value)
    if hasattr(value, "__dataclass_fields__"):
        return _redact_speculative_config(
            {f: getattr(value, f, None) for f in value.__dataclass_fields__}
        )
    return value


def _speculative_config_has_secret(value, key = None):
    if key is not None and _SECRET_KEY_PATTERN.search(str(key)) and key != "num_speculative_tokens":
        return value is not None
    if isinstance(value, dict):
        return any(_speculative_config_has_secret(v, k) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_speculative_config_has_secret(v) for v in value)
    if hasattr(value, "__dataclass_fields__"):
        return any(_speculative_config_has_secret(getattr(value, f, None), f) for f in value.__dataclass_fields__)
    return False


def _patch_vllm_log_non_default_args():
    # vLLM redacts only top-level api_key/hf_token; nested speculative_config secrets leak.
    try:
        import vllm.entrypoints.llm as llm_module
    except Exception:
        return False
    original = getattr(llm_module, "log_non_default_args", None)
    if original is None: return False
    if getattr(original, "_unsloth_redacts_speculative", False): return True

    @functools.wraps(original)
    def log_non_default_args(args, *a, **k):
        spec = getattr(args, "speculative_config", None)
        if spec is not None and _speculative_config_has_secret(spec):
            try:
                args = copy.copy(args)
                args.speculative_config = _redact_speculative_config(spec)
            except Exception:
                return None
        return original(args, *a, **k)

    log_non_default_args._unsloth_redacts_speculative = True
    llm_module.log_non_default_args = log_non_default_args
    return True


# Methods MRV2 refuses per release (vllm/config/vllm.py); 0.34 dropped V1, so V2 runs the rest.
_MRV2_UNSUPPORTED_BY_RELEASE = (
    ((0, 31), frozenset(("ngram", "ngram_gpu", "suffix", "medusa", "mlp_speculator", "custom_class"))),
    ((0, 32), frozenset(("suffix", "medusa", "mlp_speculator", "custom_class"))),
    ((0, 33), frozenset(("suffix", "custom_class"))),
    ((0, 34), frozenset()),
)
_MRV2_UNSUPPORTED_BEFORE_0_31 = frozenset((
    "ngram", "ngram_gpu", "draft_model", "suffix", "medusa", "mlp_speculator", "custom_class",
))


def _mrv2_unsupported_speculative_methods(release = None):
    release = _vllm_release() if release is None else tuple(release)
    if release is None: return _MRV2_UNSUPPORTED_BY_RELEASE[0][1]
    if release < (0, 31): return _MRV2_UNSUPPORTED_BEFORE_0_31
    unsupported = _MRV2_UNSUPPORTED_BY_RELEASE[0][1]
    for since, methods in _MRV2_UNSUPPORTED_BY_RELEASE:
        if release >= since: unsupported = methods
    return unsupported


def _speculative_method(speculative_config):
    if isinstance(speculative_config, dict): return speculative_config.get("method", None)
    return getattr(speculative_config, "method", None)


# Methods whose 'model' is a separate checkpoint vLLM loads beside the target.
_SPECULATIVE_DRAFT_METHODS = frozenset(("draft_model", "eagle", "eagle3", "mtp"))
_NOT_FOR_INFERENCE_WEIGHTS = frozenset(("training_args.bin", "optimizer.bin", "optimizer.pt", "scheduler.pt", "scaler.pt"))


def _select_draft_weight_files(files, load_format = "auto", index = None):
    # Returns GiB of DefaultModelLoader's root-level files: consolidated*.safetensors under 'auto'
    # if present, else first *.safetensors/*.bin/*.pt; None if unsized or non-default format.
    import fnmatch
    files = [(n, b) for n, b in files if "/" not in n and "\\" not in n]
    if load_format in (None, "auto"):
        load_format = "mistral" if any(fnmatch.fnmatchcase(n, "consolidated*.safetensors") for n, _ in files) else "hf"
    patterns = {
        "hf": ("*.safetensors", "*.bin", "*.pt"),
        "safetensors": ("*.safetensors",),
        "mistral": ("consolidated*.safetensors",),
        "pt": ("*.pt",),
    }.get(load_format)
    if patterns is None: return None
    for pattern in patterns:
        chosen = [(n, b) for n, b in files if fnmatch.fnmatchcase(n, pattern)]
        if not chosen: continue
        if pattern.endswith(".safetensors"):
            if index is not None:
                chosen = [(n, b) for n, b in chosen if n in index]
        else:
            chosen = [(n, b) for n, b in chosen if n not in _NOT_FOR_INFERENCE_WEIGHTS]
        if not chosen or any(b is None for _, b in chosen): return None
        return sum(b for _, b in chosen) / (1024 ** 3)
    return None


def _speculative_draft_load_format(speculative_config):
    load = speculative_config.get("draft_load_config", None)
    if isinstance(load, dict): return load.get("load_format", "auto")
    return getattr(load, "load_format", "auto") if load is not None else "auto"


_HUB_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*(/[\w.-]+)?$")


def _same_checkpoint(draft, target):
    # The same checkpoint by path (realpath, trailing slash), or a repo id and the local Hub snapshot it resolved to.
    draft, target = str(draft), str(target)
    if draft == target: return True
    if os.path.exists(draft) and os.path.exists(target):
        return os.path.realpath(draft) == os.path.realpath(target)
    for repo, path in ((draft, target), (target, draft)):
        if _HUB_REPO_ID.match(repo) and "/" in repo and os.path.isdir(path):
            if ("models--" + repo.replace("/", "--")) in os.path.realpath(path).split(os.sep):
                return True
    return False


def _speculative_draft_gb(speculative_config, target_model_name, target_revision = None):
    # Draft GiB beside the target: 0 for ngram/suffix and in-target MTP; None if unsized.
    method = speculative_config.get("method", None)
    draft = speculative_config.get("model", None)
    if method not in _SPECULATIVE_DRAFT_METHODS: return 0.0
    if method == "mtp" and (not draft or (
        _same_checkpoint(draft, target_model_name)
        and speculative_config.get("revision", None) in (None, target_revision)
    )):
        return 0.0
    if not draft or not isinstance(draft, str): return None
    load_format = _speculative_draft_load_format(speculative_config)
    index_name = "consolidated.safetensors.index.json" if load_format == "mistral" else "model.safetensors.index.json"
    if not os.path.isdir(draft) and not _HUB_REPO_ID.match(draft):
        return None  # a path that does not exist here: never sent to the Hub as a repo id
    try:
        if os.path.isdir(draft):
            files = []
            with os.scandir(draft) as entries:
                for e in entries:
                    try:
                        if e.is_file(): files.append((e.name, e.stat().st_size))
                    except OSError:
                        continue  # a dangling symlink is not a weight vLLM can load
            index = None
            for name in (index_name, "consolidated.safetensors.index.json"):
                path = os.path.join(draft, name)
                if os.path.isfile(path):
                    with open(path, "r", encoding = "utf-8") as f:
                        index = set(json.load(f).get("weight_map", {}).values())
                    break
        else:
            from huggingface_hub import HfApi
            revision = speculative_config.get("revision", None)
            info = HfApi().model_info(draft, revision = revision, files_metadata = True)
            files = [(s.rfilename, s.size) for s in (info.siblings or [])]
            index = None
            names = {n for n, _ in files}
            for name in (index_name, "consolidated.safetensors.index.json"):
                if name in names and sum(n.endswith(".safetensors") for n in names) > 1:
                    from huggingface_hub import hf_hub_download
                    with open(hf_hub_download(draft, name, revision = revision), "r", encoding = "utf-8") as f:
                        index = set(json.load(f).get("weight_map", {}).values())
                    break
    except Exception:
        return None
    return _select_draft_weight_files(files, load_format, index)


def _speculative_draft_config(speculative_config):
    draft = speculative_config.get("model", None)
    if not draft or not isinstance(draft, str): return None
    try:
        if os.path.isdir(draft):
            path = os.path.join(draft, "config.json")
        elif _HUB_REPO_ID.match(draft):
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(draft, "config.json", revision = speculative_config.get("revision", None))
        else:
            return None
        with open(path, "r", encoding = "utf-8") as f:
            config = json.load(f)
    except Exception:
        return None
    return config if isinstance(config, dict) else None


_DRAFT_MOE_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")


def _speculative_draft_rank_gb(speculative_config, draft_gb, tensor_parallel_size):
    # vLLM gives a dense draft the target's TP unless draft_tensor_parallel_size says otherwise.
    tp = max(int(tensor_parallel_size or 1), 1)
    if tp <= 1 or not draft_gb or draft_gb <= 0: return draft_gb
    if speculative_config.get("method", None) != "draft_model": return draft_gb
    if speculative_config.get("draft_tensor_parallel_size", None) not in (None, tp): return draft_gb
    if speculative_config.get("quantization", None) is not None: return draft_gb
    config = _speculative_draft_config(speculative_config)
    if config is None or config.get("model_type", None) == "mlp_speculator": return draft_gb
    if config.get("quantization_config", None) or config.get("compression_config", None): return draft_gb
    if any(config.get(k, None) for k in _DRAFT_MOE_KEYS): return draft_gb
    try:
        hidden = int(config["hidden_size"])
        layers = int(config["num_hidden_layers"])
        heads  = int(config["num_attention_heads"])
        kv     = int(config.get("num_key_value_heads", None) or heads)
        head_dim = int(config.get("head_dim", None) or hidden // heads)
    except Exception:
        return draft_gb
    if min(hidden, layers, heads, kv, head_dim) <= 0 or heads % tp: return draft_gb
    dtype = str(config.get("torch_dtype", None) or config.get("dtype", None) or "")
    element = 4 if "float32" in dtype else 2
    # Replicated on every rank: up to 4 norms per layer, q / k norms and the final norm.
    replicated = (layers * (4 * hidden + 2 * head_dim) + hidden) * (1 - 1 / tp)
    # KV heads fewer than tp: each rank keeps one whole KV head instead of kv / tp of them.
    if kv < tp: replicated += layers * 2 * hidden * head_dim * (1 - kv / tp)
    rank_gb = draft_gb / tp * 1.03 + replicated * element / (1024 ** 3)  # 3% for padding, biases and layout slack
    return min(rank_gb, draft_gb)


def _routing_replay_will_drop_speculation(config, speculative_config, enable_prefix_caching = True):
    # Before the memory estimate: True when _routing_replay_model_runner will drop this speculation (routing replay on
    # an MoE model needs Model Runner V2 on vLLM 0.31+), so the draft is never charged. Mirrors its replay_off exits.
    if speculative_config is None: return False
    try:
        from .routing_replay import routing_replay_requested, _config_is_moe, _vllm_at_least
        if not (routing_replay_requested() and _config_is_moe(config) and _vllm_at_least(0, 31)): return False
    except Exception:
        return False
    if enable_prefix_caching is False: return False
    value = os.environ.get("VLLM_USE_V2_MODEL_RUNNER", None)
    try:
        forced = None if value is None else bool(int(value.strip()))
    except ValueError:
        forced = None
    if forced is False and not _UNSLOTH_SET_V1_RUNNER: return False
    if forced is not True and is_hip():
        default_v1 = _vllm_rocm_default_v1_architectures()
        if any(a in default_v1 for a in (getattr(config, "architectures", None) or ())): return False
    return _speculative_method(speculative_config) in _mrv2_unsupported_speculative_methods()


def _resolve_speculative_depth(engine_args, args_cls):
    # num_speculative_tokens as vLLM resolves it (a draft config's n_predict, suffix's tree depth default), filled in
    # before the LoRA lookahead fit so the fit and the memory retry use the depth vLLM will check.
    spec = engine_args.get("speculative_config", None)
    if not isinstance(spec, dict) or spec.get("num_speculative_tokens", None) is not None: return spec
    good_keys = inspect.signature(args_cls).parameters
    try:
        from vllm.config import ParallelConfig
        probe = args_cls(**{k: v for k, v in engine_args.items() if k in good_keys and k != "speculative_config"},
                         speculative_config = dict(spec))
        parallel = ParallelConfig(
            tensor_parallel_size = probe.tensor_parallel_size,
            pipeline_parallel_size = probe.pipeline_parallel_size,
        )
        resolved = probe.create_speculative_config(probe.create_model_config(), parallel)
        k = int(resolved.num_speculative_tokens)
    except Exception as error:
        raise ValueError(
            f"Unsloth: could not work out num_speculative_tokens for speculative method {spec.get('method')!r} "
            f"the way vLLM does ({type(error).__name__}: {str(error)[:300]}). Pass num_speculative_tokens explicitly."
        )
    spec = {**spec, "num_speculative_tokens": k}
    engine_args["speculative_config"] = spec
    return spec


def _speculation_lookahead(speculative_config):
    # Tokens proposed per step (k); suffix defaults to suffix_decoding_max_tree_depth (24). None for a malformed or unset value so vLLM's own validation names it.
    k = speculative_config.get("num_speculative_tokens")
    if k is None:
        # Other methods take k from the draft's config (MTP / EAGLE n_predict), which only vLLM reads.
        if speculative_config.get("method", None) != "suffix": return None
        k = speculative_config.get("suffix_decoding_max_tree_depth", 24)
    if isinstance(k, bool):
        return None
    try:
        k = int(k)
    except (TypeError, ValueError, OverflowError):  # OverflowError: json.loads gives inf for 1e309
        return None
    return k if k >= 0 else None


# Most sequences the KV-sized rule picks; the memory table above it (up to 256 on 80 GB+) still wins when larger.
_KV_SIZED_MAX_NUM_SEQS_CEILING = 128
# The estimate ran 3.9% over vLLM's profiled cache on an L4 (52,736 vs 50,752 tokens): keep a margin under it.
_KV_SIZED_MAX_NUM_SEQS_MARGIN = 0.95


def _kv_sized_max_num_seqs(table_max_num_seqs, kv_max_num_seqs, config):
    """max_num_seqs from the memory table, raised to the full-length sequences the KV cache holds.

    The table keys on KV gigabytes only, so a short max_seq_length leaves most of the cache idle: 7.5 GB of
    Qwen3-4B KV holds 49 sequences of 1024 tokens but the table runs 32, and a 64-row GRPO generate call then
    decodes in two waves. With a 5% margin under the estimate every admitted sequence fits at max_seq_length, so
    the rule does not over-commit the cache (vLLM would preempt and recompute, not run out of memory).
    Only for caches that grow per token on every attention layer: sliding-window and linear-attention layers
    size their cache differently, so those models keep the table. UNSLOTH_VLLM_KV_SIZED_MAX_NUM_SEQS=0 turns it off."""
    table_max_num_seqs = max(int(table_max_num_seqs), 1)
    if os.environ.get("UNSLOTH_VLLM_KV_SIZED_MAX_NUM_SEQS", "1").strip().lower() in ("0", "false", "no", "off"):
        return table_max_num_seqs
    try:
        kv_max_num_seqs = int(kv_max_num_seqs)
        full, sliding = _kv_cache_elements_per_token(config)
        layer_types = list(getattr(config, "layer_types", None) or [])
    except Exception:
        return table_max_num_seqs
    if sliding or full <= 0 or any(t != "full_attention" for t in layer_types) or _config_has_state_layers(config):
        return table_max_num_seqs
    if _wide_cudagraph_default_device():
        # vLLM widens its default CUDA graph grids on SM100 unless the capture range is pinned, which this rule needs.
        return table_max_num_seqs
    kv_max_num_seqs = int(kv_max_num_seqs * _KV_SIZED_MAX_NUM_SEQS_MARGIN)
    # At most the decode batches the table's CUDA graphs already cover (2 x table), so no decode step runs eager.
    ceiling = min(_KV_SIZED_MAX_NUM_SEQS_CEILING, _table_cudagraph_capture_size(table_max_num_seqs))
    return max(table_max_num_seqs, min(kv_max_num_seqs, ceiling))


def _config_has_state_layers(config):
    # Mamba / SSM hybrids (Nemotron-H, Jamba, Falcon-H1) describe layers outside layer_types; their per-sequence
    # state is not in the KV estimate, so more sequences can cost memory the estimate never saw.
    from .routing_replay import _config_is_hybrid_attention
    if _config_is_hybrid_attention(config):
        return True
    for sub in (config, getattr(config, "text_config", None)):
        if sub is None:
            continue
        for name in ("layers_block_type", "hybrid_override_pattern", "attn_layer_period", "ssm_state_size",
                     "mamba_d_state", "mamba_expand", "ssm_cfg"):
            if getattr(sub, name, None) not in (None, "", [], ()):
                return True
    return False


def _wide_cudagraph_default_device():
    try:
        return torch.cuda.is_available() and torch.version.cuda is not None and torch.cuda.get_device_capability()[0] == 10
    except Exception:
        return False


def _table_cudagraph_capture_size(table_max_num_seqs):
    # vLLM's default capture ceiling for max_num_seqs = table (min(2 x max_num_seqs, 512) without speculation).
    return min(2 * max(int(table_max_num_seqs), 1), 512)


def _cudagraph_capture_pinned(compilation_config, table_max_num_seqs, enforce_eager = False):
    """True when compilation_config caps CUDA graph capture at the table's size (or enforce_eager captures none)."""
    if enforce_eager:
        return True
    if compilation_config is None or isinstance(compilation_config, int):
        # An int sets only the compile mode: vLLM V1 still captures FULL_DECODE_ONLY graphs over its default range.
        return False
    size = getattr(compilation_config, "max_cudagraph_capture_size", None)
    return size is not None and int(size) <= _table_cudagraph_capture_size(table_max_num_seqs)


def _fit_max_num_seqs_to_speculation(max_num_seqs, max_num_batched_tokens, speculative_config):
    # vLLM with LoRA and speculation refuses max_num_batched_tokens < max_num_seqs * (k + 1) (EngineArgs.create_engine_config).
    k = _speculation_lookahead(speculative_config)
    if k is None:
        return int(max_num_seqs)
    return min(int(max_num_seqs), max(int(max_num_batched_tokens) // (k + 1), 1))


def _fit_max_num_batched_tokens_to_speculation(max_num_seqs, max_num_batched_tokens, speculative_config):
    # max_num_seqs never drops below 1, so a budget under k + 1 tokens needs the budget raised.
    k = _speculation_lookahead(speculative_config)
    if k is None:
        return int(max_num_batched_tokens)
    return max(int(max_num_batched_tokens), int(max_num_seqs) * (k + 1))


def _shrink_for_memory_retry(max_num_seqs, max_num_batched_tokens, max_seq_length, speculative_config = None):
    # Memory retry keeps 3/4 of the sequences, caps tokens at a full batch of them, then refits the LoRA + speculation lower bound the shrink can break.
    max_num_seqs = max(int(max_num_seqs * 0.75), 1)
    max_num_batched_tokens = min(max_num_batched_tokens, max_num_seqs * max_seq_length)
    if speculative_config is not None:
        max_num_seqs = _fit_max_num_seqs_to_speculation(max_num_seqs, max_num_batched_tokens, speculative_config)
        max_num_batched_tokens = _fit_max_num_batched_tokens_to_speculation(
            max_num_seqs, max_num_batched_tokens, speculative_config,
        )
    return max_num_seqs, max_num_batched_tokens


def _padded_vocab_ids(config):
    # Written by tokenizer_utils._suppress_padded_rows (add_new_tokens(pad_to_multiple_of = ...)).
    get_text_config = getattr(config, "get_text_config", None)
    text_config = get_text_config() if callable(get_text_config) else config
    return list(getattr(text_config, "unsloth_vocab_pad_ids", None) or [])
pass


# Config fields naming the token a processor expands into an image / video / audio span. The model never emits them,
# but vLLM samples every row; one in a completion makes the training forward count more placeholders than features.
_MULTIMODAL_PLACEHOLDER_FIELDS = (
    "image_token_id", "image_token_index", "video_token_id", "video_token_index", "audio_token_id", "audio_token_index",
)


def _multimodal_placeholder_ids(config):
    """Sorted multimodal placeholder token ids a VLM config names (top level or text config), inside the text vocab."""
    holders = [config]
    get_text_config = getattr(config, "get_text_config", None)
    try:
        text_config = get_text_config() if callable(get_text_config) else None
    except Exception:
        text_config = None
    if text_config is not None and text_config is not config:
        holders.append(text_config)
    vocab_size = None
    for holder in reversed(holders):
        value = getattr(holder, "vocab_size", None)
        if type(value) is int and value > 0:
            vocab_size = value
            break
    ids = set()
    for holder in holders:
        for name in _MULTIMODAL_PLACEHOLDER_FIELDS:
            value = getattr(holder, name, None)
            if type(value) is int and value >= 0 and (vocab_size is None or value < vocab_size):
                ids.add(value)
    return sorted(ids)
pass


def _suppress_vllm_unsampleable_ids(llm, config, speculative = False):
    """Mask padded vocabulary rows and multimodal placeholder ids to -inf in a loaded engine. Placeholders alone never
    fail the load: an engine that cannot mask them under speculation keeps them sampleable, with a message."""
    padded_ids = _padded_vocab_ids(config)
    seen = set(padded_ids)
    placeholder_ids = [i for i in _multimodal_placeholder_ids(config) if i not in seen]
    if not padded_ids and not placeholder_ids:
        return llm
    try:
        llm = suppress_vllm_padded_vocab(llm, list(padded_ids) + placeholder_ids, speculative = speculative)
        if placeholder_ids:
            # GRPO keeps the fused full-vocabulary scorer when these are the only masked ids.
            llm._unsloth_placeholder_ids = tuple(placeholder_ids)
        return llm
    except RuntimeError:
        if padded_ids:
            raise
        print(
            f"Unsloth: this vLLM engine cannot mask the multimodal placeholder ids {placeholder_ids} under "
            "speculative decoding, so a rollout could sample one."
        )
        return llm
pass


def suppress_vllm_padded_vocab(llm, padded_ids, speculative = False):
    """vLLM samples every row of config.vocab_size and ignores generation_config.suppress_tokens,
    so alignment rows from add_new_tokens(pad_to_multiple_of = ...) could be emitted as ids no
    tokenizer token has. Bias them to -inf on every request the engine core receives: a finite bias
    such as the OpenAI API's -100 only shifts the row, so a large enough logit could still win.
    Records the bias on llm._unsloth_padded_vocab_bias so GRPO support scoring can apply it too.
    Idempotent."""
    pad_bias = float("-inf")
    bias = {int(i): pad_bias for i in padded_ids}
    engine = getattr(llm, "llm_engine", None) or llm
    masked = []

    def _record():
        try:
            llm._unsloth_padded_vocab_bias = (tuple(bias), pad_bias)
        except Exception:
            pass
        return llm

    def _mask_in_model():
        # The runner samples and verifies drafts from compute_logits; needs an in-process engine.
        if masked:
            return True
        try:
            core = getattr(engine, "engine_core", None)
            core = getattr(core, "engine_core", core)
            executor = getattr(core, "model_executor", None) or engine.model_executor
            runner = executor.driver_worker.model_runner
            model = runner.model
            method = model.compute_logits
        except Exception:
            return False
        if getattr(runner, "batch_sharder", None) is not None:
            # Batch-sharded sampling (MRV2, TP > 1) bypasses compute_logits.
            try:
                runner.batch_sharder = None
            except Exception:
                return False
            print("Unsloth: batch-sharded sampling is turned off so padded vocabulary rows stay masked.")
        if not getattr(method, "_unsloth_padded_vocab", False):
            indices = {}
            pad_ids = list(bias)

            @functools.wraps(method)
            def compute_logits_without_padded_vocab(*args, **kwargs):
                logits = method(*args, **kwargs)
                if isinstance(logits, torch.Tensor) and logits.ndim > 0:
                    key = (logits.device, logits.shape[-1])
                    index = indices.get(key)
                    if index is None:
                        ids = [i for i in pad_ids if i < logits.shape[-1]]
                        index = indices[key] = torch.tensor(ids, dtype = torch.long, device = logits.device)
                    logits.index_fill_(-1, index, pad_bias)
                return logits

            compute_logits_without_padded_vocab._unsloth_padded_vocab = True
            try:
                model.compute_logits = compute_logits_without_padded_vocab
            except Exception:
                return False
        masked.append(True)
        return True

    if speculative:
        # vLLM 0.29 rejects logit_bias under spec decoding; older V1 only warns and drops it.
        if _mask_in_model():
            return _record()
        raise RuntimeError(
            "Unsloth: vLLM does not support logit_bias with speculative decoding, and this engine's model could not "
            "be patched to mask the padded vocabulary rows, so they would stay sampleable. Drop speculative_config "
            "(or UNSLOTH_VLLM_SUFFIX_DECODING) for this model."
        )
    try:
        # Model Runner V2 refuses a request with more logit_bias entries than this.
        from vllm.v1.worker.gpu.sample.logit_bias import MAX_NUM_LOGIT_BIAS_TOKENS as max_bias
    except Exception:
        max_bias = 1024
    warned = []

    def _bias_request(request):
        params = getattr(request, "sampling_params", None)
        if params is None or not hasattr(params, "logit_bias"):
            # Pooling request: nothing is sampled.
            return
        current = params.logit_bias or {}
        if all(current.get(i) == pad_bias for i in bias):
            return
        merged = {**current, **bias}
        if len(merged) > max_bias:
            if _mask_in_model():
                return
            if not warned:
                warned.append(True)
                print(
                    f"Unsloth: {len(merged)} logit_bias entries exceed vLLM's limit of {max_bias}, so "
                    "this padded vocabulary's alignment rows stay sampleable for such requests."
                )
            return
        params = copy.copy(params)
        params.logit_bias = merged
        request.sampling_params = params

    # Every request reaches add_request / add_request_async, so biasing there covers all once.
    client = getattr(engine, "engine_core", None)
    v1 = client is not None and any(
        getattr(client, name, None) is not None for name in ("add_request", "add_request_async")
    )
    if v1 and len(bias) > max_bias and _mask_in_model():
        return _record()
    hooked = False
    for name in ("add_request", "add_request_async"):
        method = getattr(client, name, None) if client is not None else None
        if method is None:
            continue
        hooked = True
        if getattr(method, "_unsloth_padded_vocab", False):
            continue
        if inspect.iscoroutinefunction(method):
            @functools.wraps(method)
            async def add_request_without_padded_vocab(request, *args, _method = method, **kwargs):
                _bias_request(request)
                return await _method(request, *args, **kwargs)
        else:
            @functools.wraps(method)
            def add_request_without_padded_vocab(request, *args, _method = method, **kwargs):
                _bias_request(request)
                return _method(request, *args, **kwargs)
        add_request_without_padded_vocab._unsloth_padded_vocab = True
        setattr(client, name, add_request_without_padded_vocab)
    if not hooked:
        # V0 engine (vLLM < 0.11, or 0.10.x choosing V0): add_request paths, including n > 1 children, end in
        # _add_processed_request; V0 rejects logit_bias ids >= len(tokenizer), which alignment rows are by definition,
        # so a per-request logits processor applies the same bias.
        v0 = engine if hasattr(engine, "_add_processed_request") else getattr(engine, "engine", None)
        if (getattr(getattr(v0, "scheduler_config", None), "num_scheduler_steps", 1) or 1) > 1:
            # V0 multi-step decoding rejects logits processors (LLMEngine.add_request).
            print("Unsloth: vLLM multi-step decoding takes no logits processors, so padded vocabulary rows stay sampleable.")
            return llm
        method = getattr(v0, "_add_processed_request", None)
        if method is None:
            print("Unsloth: this vLLM engine has no known request ingress, so padded vocabulary rows stay sampleable.")
            return llm
        if not getattr(method, "_unsloth_padded_vocab", False):
            indices = {}
            pad_ids = list(bias)

            def _bias_padded_rows(token_ids, logits):
                index = indices.get(logits.device)
                if index is None:
                    index = indices[logits.device] = torch.tensor(pad_ids, dtype = torch.long, device = logits.device)
                logits[index] = pad_bias
                return logits

            @functools.wraps(method)
            def _add_processed_request_without_padded_vocab(*args, **kwargs):
                params = kwargs.get("params", None)
                if params is not None and hasattr(params, "logits_processors"):
                    processors = list(params.logits_processors or [])
                    if _bias_padded_rows not in processors:
                        params = copy.copy(params)
                        # A fresh list: V0 extends it in place with its own processors.
                        params.logits_processors = processors + [_bias_padded_rows]
                        kwargs["params"] = params
                return method(*args, **kwargs)

            _add_processed_request_without_padded_vocab._unsloth_padded_vocab = True
            v0._add_processed_request = _add_processed_request_without_padded_vocab
    elif len(bias) > max_bias:
        # Every request is refused the bias in _bias_request: nothing is suppressed.
        return llm
    return _record()
pass


def _warn_padded_vocab_for_serve(config):
    # return_args builds a separate `vllm serve` with no engine to hook; neither --generation-config nor
    # --override-generation-config can carry logit_bias (vLLM reads only temperature, top_p, top_k, min_p,
    # repetition_penalty and max_new_tokens).
    padded_ids = _padded_vocab_ids(config)
    if padded_ids:
        print(
            f"Unsloth: this model has {len(padded_ids)} padded vocabulary rows ({min(padded_ids)} to "
            f"{max(padded_ids)}) that no token has, and `vllm serve` does not suppress them. Send "
            f"logit_bias = {{id: -100}} for those ids with every request (the OpenAI API accepts it)."
        )
    return padded_ids
pass


def _fp32_lm_head_mode():
    # "on" (=1), "off" (=0), or "auto" (unset): the colocated GRPO default, which follows the trainer scorers.
    value = os.environ.get("UNSLOTH_VLLM_FP32_LM_HEAD", "").strip().lower()
    if value in ("1", "true", "on", "yes"):
        return "on"
    if value in ("0", "false", "off", "no"):
        return "off"
    return "auto"


def _fp32_lm_head_requested():
    return _fp32_lm_head_mode() == "on"


def _trainer_fp32_lm_head_default():
    # The trainer scorers read the flag once, at import, as a def-time default: the rollout head follows it, so an
    # fp32 head is only requested where old / new logps project in fp32 too (CUDA, not ROCm, fp32 fused logits).
    try:
        from unsloth_zoo.rl_replacements import chunked_hidden_states_selective_log_softmax as scorer
        params = inspect.signature(scorer).parameters
        return any(name in params and params[name].default is True for name in ("fp32_lm_head", "fp32_lm_head_cuda"))
    except Exception:
        return False


def _vllm_supports_fp32_lm_head():
    # Generation models honour hf_overrides head_dtype from vLLM 0.26.0 (LogitsProcessor._apply_head);
    # older versions silently ignore it, so detect the method rather than trust the override.
    try:
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
    except Exception:
        return False
    return hasattr(LogitsProcessor, "_apply_head")


def _patch_vllm_fp32_lm_head_excluded_quant():
    # vLLM 0.26.0 - 0.28.x only accept UnquantizedEmbeddingMethod for a head_dtype override, but a
    # quant config that excludes lm_head (ModelOpt FP8 / NVFP4) hands out UnquantizedLinearMethod,
    # so _apply_head raises although the weight is plain. Backport the 0.29.0 guard: swap in an
    # UnquantizedEmbeddingMethod for that one call. A truly quantized head (GGUF, AWQ / GPTQ lm_head)
    # cannot run in fp32, and every vLLM raises for it: project it in the model dtype instead, once noted.
    try:
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    except Exception:
        return False
    original = getattr(LogitsProcessor, "_apply_head", None)
    if original is None or getattr(original, "_unsloth_excluded_quant_patched", False):
        return False
    code = getattr(original, "__code__", None)
    # vLLM >= 0.29.0 already accepts both.
    backport = code is not None and "UnquantizedLinearMethod" not in code.co_names
    embedding_method = UnquantizedEmbeddingMethod()
    noted = []

    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        quant_method = getattr(lm_head, "quant_method", None)
        if getattr(self, "head_dtype", None) is None or self.head_dtype == hidden_states.dtype:
            return original(self, lm_head, hidden_states, embedding_bias)
        if not isinstance(quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)):
            if not noted:
                noted.append(True)
                print(
                    f"Unsloth: the lm_head is quantized ({type(quant_method).__name__}), so vLLM keeps "
                    f"rollout logits in {hidden_states.dtype} instead of an fp32 lm_head."
                )
            return quant_method.apply(lm_head, hidden_states, bias = embedding_bias)
        if backport and not isinstance(quant_method, UnquantizedEmbeddingMethod):
            lm_head.quant_method = embedding_method
            try:
                return original(self, lm_head, hidden_states, embedding_bias)
            finally:
                lm_head.quant_method = quant_method
        return original(self, lm_head, hidden_states, embedding_bias)

    _apply_head._unsloth_excluded_quant_patched = True
    _apply_head.__wrapped__ = original
    LogitsProcessor._apply_head = _apply_head
    return True


def _vllm_fp32_lm_head_overrides(training):
    # Explicit =1 raises rather than half-applying: the trainer reads the same flag, and only both sides in
    # fp32 pays off. Unset (auto) requests it only where it holds on both sides and is silent otherwise.
    mode = _fp32_lm_head_mode()
    if not training or mode == "off":
        return {}
    if mode == "auto":
        if not _trainer_fp32_lm_head_default() or not _vllm_supports_fp32_lm_head():
            return {}
        try:
            from vllm.platforms import current_platform
            if not current_platform.is_cuda():
                return {}
        except Exception:
            return {}
    elif not _vllm_supports_fp32_lm_head():
        raise RuntimeError(
            f"Unsloth: UNSLOTH_VLLM_FP32_LM_HEAD=1 needs vLLM >= 0.26.0 for an fp32 lm_head, "
            f"but found vLLM {vllm_version}. Upgrade vLLM or unset UNSLOTH_VLLM_FP32_LM_HEAD."
        )
    _patch_vllm_fp32_lm_head_excluded_quant()
    return {"head_dtype": "float32"}


def _warn_fp32_lm_head_set_late():
    # Trainer reads UNSLOTH_VLLM_FP32_LM_HEAD at def time; setting it late makes logps differ.
    rl = sys.modules.get("unsloth_zoo.rl_replacements")
    if rl is None:
        return False
    stale = []
    for name in ("chunked_hidden_states_selective_log_softmax", "chunked_hidden_states_selective_log_softmax_recompute"):
        try:
            params = inspect.signature(getattr(rl, name)).parameters
            default = params["fp32_lm_head"].default
        except Exception:
            continue
        # The unset default already projects a CUDA head in fp32.
        cuda_default = params["fp32_lm_head_cuda"].default if "fp32_lm_head_cuda" in params else False
        if default is False and cuda_default is not True:
            stale.append(name)
    if stale:
        print(
            "Unsloth: UNSLOTH_VLLM_FP32_LM_HEAD=1 was set after Unsloth was imported, so vLLM scores "
            "rollouts with an fp32 lm_head but the trainer still projects in 16-bit. Set it before "
            "`import unsloth` for matching logprobs."
        )
    return bool(stale)


# vLLM's "auto" keeps the Gated DeltaNet state in the model dtype unless the config names one
# (Qwen3-Next does not); training uses float32, so a bf16 rollout state drifts logprobs.
_VLLM_MAMBA_SSM_DTYPE_ALIASES = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}


def _vllm_mamba_dtype_choices():
    # vLLM 0.11.2 accepts "auto" / "float32"; later ones add "float16" / "bfloat16".
    try:
        import typing
        from vllm.config.cache import MambaDType
        choices = tuple(typing.get_args(MambaDType))
        if choices:
            return choices
    except Exception:
        pass
    return ("auto", "float32")


def _vllm_gdn_reads_ssm_dtype():
    # Before vLLM 0.17 the Gated DeltaNet state ignores mamba_ssm_cache_dtype.
    try:
        import inspect
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator
        fn = MambaStateDtypeCalculator.gated_delta_net_state_dtype
        return "mamba_ssm_cache_dtype" in inspect.signature(fn).parameters
    except Exception:
        return False


def _vllm_prefix_caching(enable_prefix_caching):
    """Off on CUDA below sm75 (https://github.com/huggingface/trl/issues/2798), even for None."""
    if DEVICE_TYPE == "cuda":
        major_version, minor_version = torch.cuda.get_device_capability(get_target_device())
        if (major_version < 7) or (major_version == 7 and minor_version < 5):
            print("Unsloth: Your GPU does not support prefix caching - will disable!")
            return False
    return enable_prefix_caching
pass


def _vllm_colocated_cache_args(engine_arg_keys, enable_prefix_caching):
    """KV cache args for an in-process (colocated) engine; only keys this vLLM has.

    enable_extensible_kv_cache=False: vLLM >= 0.34's cap on torch's allocator survives sleep, so the
    trainer cannot reuse memory freed by UNSLOTH_VLLM_STANDBY.
    prefix_cache_retention_interval=None: vLLM >= 0.29's default 0 stops sliding-window / Mamba / GDN
    groups reusing the previous multi-turn completion. The deprecated env var still wins.
    """
    args = {}
    if "enable_extensible_kv_cache" in engine_arg_keys:
        args["enable_extensible_kv_cache"] = False
    if (enable_prefix_caching and "prefix_cache_retention_interval" in engine_arg_keys
            and "VLLM_PREFIX_CACHE_RETENTION_INTERVAL" not in os.environ):
        args["prefix_cache_retention_interval"] = None
    return args


def _vllm_mamba_ssm_cache_dtype_args(config, engine_arg_keys, training, choices = None, gdn_reads_ssm = None):
    # (engine args to add, message or None). Unset env: nothing is passed.
    value = os.environ.get("UNSLOTH_VLLM_MAMBA_SSM_CACHE_DTYPE", "").strip().lower()
    value = _VLLM_MAMBA_SSM_DTYPE_ALIASES.get(value, value)
    has_arg = "mamba_ssm_cache_dtype" in engine_arg_keys
    # Gated DeltaNet only: MiniMax ignores the field and KDA rejects float16.
    text_config = getattr(config, "text_config", None) or config
    is_gdn = getattr(text_config, "linear_key_head_dim", None) is not None
    if is_gdn and has_arg and gdn_reads_ssm is None:
        gdn_reads_ssm = _vllm_gdn_reads_ssm_dtype()
    if not value:
        if (training and has_arg and is_gdn and gdn_reads_ssm
                and getattr(text_config, "mamba_ssm_dtype", None) is None):
            return {}, (
                "Unsloth: vLLM keeps this model's Gated DeltaNet state in the model dtype during "
                "rollouts. Set UNSLOTH_VLLM_MAMBA_SSM_CACHE_DTYPE=float32 to match training more closely."
            )
        return {}, None
    if not has_arg:
        return {}, "Unsloth: UNSLOTH_VLLM_MAMBA_SSM_CACHE_DTYPE ignored: this vLLM has no mamba_ssm_cache_dtype."
    choices = _vllm_mamba_dtype_choices() if choices is None else choices
    if value not in choices:
        return {}, (
            f"Unsloth: UNSLOTH_VLLM_MAMBA_SSM_CACHE_DTYPE={value!r} ignored: this vLLM accepts {', '.join(choices)}."
        )
    if not is_gdn:
        return {}, (
            "Unsloth: UNSLOTH_VLLM_MAMBA_SSM_CACHE_DTYPE ignored: it is only supported for Gated DeltaNet "
            "models (Qwen3-Next, Qwen3.5)."
        )
    if not gdn_reads_ssm:
        return {}, (
            "Unsloth: UNSLOTH_VLLM_MAMBA_SSM_CACHE_DTYPE ignored: this vLLM sizes the Gated DeltaNet "
            "state from mamba_cache_dtype only (vLLM < 0.17)."
        )
    return {"mamba_ssm_cache_dtype": value}, None


def _vllm_replayssm_mode():
    value = os.environ.get("UNSLOTH_VLLM_REPLAYSSM", "").strip().lower()
    if value in ("0", "false", "off", "no"):
        return "off"
    if value in ("1", "true", "on", "yes"):
        return "on"
    return "auto"


def _vllm_replayssm_skip_reason(config, engine_arg_keys, device_type):
    model_type = getattr(getattr(config, "text_config", None) or config, "model_type", None)
    if model_type not in _REPLAYSSM_MODEL_TYPES:
        return f"model type {model_type!r} has no ReplaySSM support in vLLM"
    if device_type != "cuda":
        return f"ReplaySSM is CUDA only, this is {device_type}"
    if "use_replayssm" not in engine_arg_keys:
        return "this vLLM has no `use_replayssm` engine arg"
    return None


# True while VLLM_USE_V2_MODEL_RUNNER=0 was set by load_vllm for ReplaySSM, so it may be undone.
_UNSLOTH_SET_V1_RUNNER = False


def _vllm_disable_envs_cache():
    # vLLM caches env reads (envs.enable_envs_cache); the next engine must see the change.
    try:
        import vllm.envs as vllm_envs
        disable = getattr(vllm_envs, "disable_envs_cache", None)
        if disable is not None:
            disable()
    except Exception:
        pass



# vLLM 0.31 ROCM_DEFAULT_MRV1_ARCHITECTURES: V1 on ROCm when the runner is unset; gone in 0.32 (#56360).
_ROCM_DEFAULT_MRV1_ARCHITECTURES = frozenset((
    "DeepseekV32ForCausalLM", "DeepseekV4ForCausalLM", "GlmMoeDsaForCausalLM",
))


def _vllm_rocm_default_v1_architectures():
    try:
        import importlib
        module = importlib.import_module("vllm.config.vllm")
    except Exception:
        module = None
    if module is not None:
        return frozenset(getattr(module, "ROCM_DEFAULT_MRV1_ARCHITECTURES", None) or ())
    from .routing_replay import _vllm_at_least
    return frozenset() if _vllm_at_least(0, 32) else _ROCM_DEFAULT_MRV1_ARCHITECTURES


def _routing_replay_model_runner(engine_args, config = None):
    """vLLM 0.31+ captures routed experts only on MRV2 with prefix caching
    (_verify_aux_output_compatibility). Takes back a V1 runner left by ReplaySSM, drops suffix
    decoding, else turns routing replay off. Returns None, "restored_v2", "replay_off" or
    "speculation_off"."""
    global _UNSLOTH_SET_V1_RUNNER
    if not engine_args.get("enable_return_routed_experts"):
        return None
    from .routing_replay import _vllm_at_least, ROUTING_REPLAY_ENV
    if not _vllm_at_least(0, 31):
        return None
    if engine_args.get("enable_prefix_caching", True) is False:
        engine_args.pop("enable_return_routed_experts", None)
        engine_args.pop("async_scheduling", None)
        warnings.warn(
            f"Unsloth: {ROUTING_REPLAY_ENV}=1 is off for this engine: prefix caching is off (on "
            "request, or on a GPU below compute capability 7.5), and this vLLM captures routed "
            "experts only with prefix caching on.",
            stacklevel = 2,
        )
        return "replay_off"
    action = None
    value = os.environ.get("VLLM_USE_V2_MODEL_RUNNER", None)
    try:
        forced = None if value is None else bool(int(value.strip()))
    except ValueError:
        forced = None
    v1 = forced is False
    if forced is not True and not (v1 and not _UNSLOTH_SET_V1_RUNNER) and is_hip():
        default_v1 = _vllm_rocm_default_v1_architectures()
        architectures = [a for a in (getattr(config, "architectures", None) or ()) if a in default_v1]
        if architectures:
            engine_args.pop("enable_return_routed_experts", None)
            engine_args.pop("async_scheduling", None)
            warnings.warn(
                f"Unsloth: {ROUTING_REPLAY_ENV}=1 is off for this engine: on ROCm vLLM runs "
                f"{', '.join(architectures)} on Model Runner V1, and this vLLM captures routed "
                "experts only on V2. Set VLLM_USE_V2_MODEL_RUNNER=1 to use routing replay.",
                stacklevel = 2,
            )
            return "replay_off"
    if v1:
        if not _UNSLOTH_SET_V1_RUNNER:
            engine_args.pop("enable_return_routed_experts", None)
            engine_args.pop("async_scheduling", None)
            warnings.warn(
                f"Unsloth: {ROUTING_REPLAY_ENV}=1 is off for this engine: VLLM_USE_V2_MODEL_RUNNER=0 selects "
                "Model Runner V1, and this vLLM captures routed experts only on V2. Unset "
                "VLLM_USE_V2_MODEL_RUNNER to use routing replay.",
                stacklevel = 2,
            )
            return "replay_off"
        os.environ.pop("VLLM_USE_V2_MODEL_RUNNER", None)
        _UNSLOTH_SET_V1_RUNNER = False
        _vllm_disable_envs_cache()
        print("Unsloth: routing replay needs vLLM Model Runner V2; dropping the V1 runner an earlier ReplaySSM load set.")
        action = "restored_v2"
    speculative_config = engine_args.get("speculative_config", None)
    method = _speculative_method(speculative_config)
    if speculative_config is not None and method in _mrv2_unsupported_speculative_methods():
        engine_args.pop("speculative_config", None)
        what = "suffix decoding" if method == "suffix" else f"speculative method {method!r}"
        print(
            f"Unsloth: {what} is off for this engine: vLLM Model Runner V2 does not run it, and "
            f"routing replay ({ROUTING_REPLAY_ENV}=1) needs V2 on this vLLM."
        )
        action = action or "speculation_off"
    elif isinstance(speculative_config, dict) and speculative_config.get("enable_adaptive_verification", False):
        # vLLM refuses routed-expert capture with adaptive verification (_verify_aux_output_compatibility).
        engine_args["speculative_config"] = {**speculative_config, "enable_adaptive_verification": False}
        warnings.warn(
            f"Unsloth: routing replay ({ROUTING_REPLAY_ENV}=1) turns off adaptive speculative verification, "
            "which vLLM cannot combine with routed-expert capture.",
            stacklevel = 2,
        )
    return action


def _is_vllm_replayssm_refusal(error_text):
    # vLLM 0.29 with speculation turns ReplaySSM into RecoverSSM; only Kimi KDA supports it.
    error_text = str(error_text).lower()
    return "replayssm" in error_text or "recoverssm" in error_text


def _is_memory_profiling_race_error(error_text):
    # Another process on a shared GPU freed memory mid-profile; transient and retryable by repeating the identical load.
    error_text = str(error_text).lower()
    return any(marker in error_text for marker in _MEMORY_PROFILING_RACE_MARKERS)


def _is_out_of_memory_error(error_text):
    # A real out of memory condition, as opposed to any text that merely contains alloc or the word memory.
    error_text = str(error_text).lower()
    # Race text wins over OOM text, and OOM wins over the expandable segments clash (torch's OOM
    # text only suggests it); 'Error in memory profiling' can only mean the race.
    if _is_memory_profiling_race_error(error_text):
        return False
    return any(marker in error_text for marker in _OUT_OF_MEMORY_MARKERS)


def _is_expandable_segments_error(error_text):
    # Standby with expandable_segments:True is a config clash; OOM text names it, so OOM wins.
    error_text = str(error_text).lower()
    if _is_out_of_memory_error(error_text):
        return False
    return any(marker in error_text for marker in _EXPANDABLE_SEGMENTS_MARKERS)


def _expandable_segments_env_vars():
    return [
        key for key in _ALLOC_CONF_ENV_VARS
        if "expandable_segments:true" in os.environ.get(key, "").lower()
    ]


def _expandable_segments_standby_message(error):
    # torch reads the allocator config at import (2.10+) or first allocation, so set the env var
    # before import unsloth; silencing the guard risks a crash (pytorch/pytorch issue 147851).
    offenders = _expandable_segments_env_vars()
    if len(offenders) == 0:
        # Not visible in this process (child process env, or already cleared), so all three are named rather than guessed.
        offenders = list(_ALLOC_CONF_ENV_VARS)
        which = "your allocator config (" + ", ".join(offenders) + ")"
    else:
        which = ", ".join(offenders)
    return (
        f"Unsloth: vLLM standby mode cannot start because `expandable_segments:True` is set in {which}.\n"
        f"This is a configuration clash, NOT an out of memory error, so lowering "
        f"`gpu_memory_utilization` or using 4bit will not help.\n"
        f"Standby mode uses vLLM's CuMemAllocator, which is incompatible with expandable segments.\n"
        f"Try one of these fixes:\n"
        f"  1. Set `os.environ['UNSLOTH_VLLM_STANDBY'] = '1'` BEFORE `import unsloth`, so Unsloth "
        f"removes `expandable_segments` for you (in notebooks, restart and run the cells in order)\n"
        f"  2. Remove `expandable_segments:True` yourself before importing unsloth, for example "
        f"`os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''` (`PYTORCH_HIP_ALLOC_CONF` on AMD ROCm, "
        f"`PYTORCH_ALLOC_CONF` on torch >= 2.10)\n"
        f"  3. Disable standby mode: remove os.environ['UNSLOTH_VLLM_STANDBY'] = '1'\n"
        f"Original error: {error}"
    )


def _memory_profiling_race_message(error, trials = 0, unsloth_vllm_standby = False):
    # Free VRAM rose: no shortage or OOM advice; an assert compares two free-memory snapshots.
    attempts = ""
    if trials > 1:
        attempts = f"Unsloth already tried loading {trials} times.\n"
    standby_note = ""
    if unsloth_vllm_standby:
        # CuMemAllocator is a process-wide singleton and the engine runs in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0),
        # so the failed pool stays live; only a fresh process is safe.
        standby_note = (
            "Standby mode is on, so Unsloth cannot safely reload inside this process: "
            "vLLM's CuMemAllocator is a process wide singleton that still holds the failed "
            "attempt's weights. Re-run the script, or restart the notebook kernel, and load again.\n"
        )
    return (
        f"Unsloth: vLLM could not finish memory profiling because another process sharing this GPU "
        f"released memory while vLLM was measuring it.\n"
        f"This is a transient race on a shared GPU, NOT an out of memory error. Free VRAM went up "
        f"during profiling rather than down, so lowering `gpu_memory_utilization`, using 4bit or "
        f"picking a smaller model will not help.\n"
        f"{attempts}"
        f"{standby_note}"
        f"Try one of these fixes:\n"
        f"  1. Load the model again. The race is timing dependent and usually clears by itself\n"
        f"  2. Load when the GPU is not shared, for example by pinning one to this process with "
        f"CUDA_VISIBLE_DEVICES\n"
        f"  3. Skip profiling altogether by fixing the KV cache size, for example "
        f"kv_cache_memory_bytes=64_000_000_000\n"
        f"Original error: {error}"
    )


def _dynamo_engine_registries():
    # Both pin a compiled vLLM model; vLLM never removes them when engine startup fails.
    registries = []
    try:
        from torch._dynamo import eval_frame
        registries.append(eval_frame.cached_backends)
    except Exception:
        pass
    try:
        from torch._dynamo import convert_frame
        registries.append(convert_frame._bytecode_hooks)
    except Exception:
        pass
    return [registry for registry in registries if isinstance(registry, dict)]
pass


def _snapshot_dynamo_engine_registries():
    return [(registry, set(registry.keys())) for registry in _dynamo_engine_registries()]
pass


def _is_vllm_registry_entry(value):
    # vLLM's entries only (others may compile meanwhile); unwrap torch's _TorchCompileWrapper.compiler_fn.
    for _ in range(4):
        inner = getattr(value, "_torchdynamo_orig_backend", None) or getattr(value, "compiler_fn", None)
        if inner is None or inner is value: break
        value = inner
    owner = getattr(value, "__self__", value)
    return type(owner).__module__.split(".", 1)[0] == "vllm"
pass


def _release_failed_vllm_engine(snapshot):
    for registry, keys_before in snapshot:
        for key in list(registry.keys()):
            if key in keys_before: continue
            try:
                if _is_vllm_registry_entry(registry[key]): registry.pop(key, None)
            except Exception:
                pass
    collect_garbage(after = _device_empty_cache)
pass


def _vllm_cascade_attn_needs_disable(vllm_version, major_version):
    """Never returns a force-on: an explicit False would undo vLLM >= 0.18's disabled default."""
    return major_version < 9 and Version(str(vllm_version)) < Version("0.11.1")


def _score_centering_k():
    # UNSLOTH_GRPO_SCORE_CENTERING=k: the GRPO rollouts return the sampler's top-k head.
    try:
        from .score_centering import score_centering_top_k
        return score_centering_top_k()
    except ValueError:
        raise
    except Exception:
        return 0


def load_vllm(
    model_name             : str   = "unsloth/Llama-3.2-3B-Instruct-unsloth-bnb-4bit",
    config                 = None,
    gpu_memory_utilization : float = 0.8,
    max_seq_length         : int   = 8192,
    dtype                  : torch.dtype = None,
    training               : bool = True,
    float8_kv_cache        : bool = False,
    random_state           : int  = 0,
    enable_lora            : bool = True,
    max_lora_rank          : int  = 16,
    max_loras              : int  = 1,
    use_async              : bool = False,
    use_engine             : bool = False,
    disable_log_stats      : bool = False,
    enforce_eager          : bool = False, # Good for debugging
    enable_prefix_caching  : bool = True,
    compilation_config     : int  = 3, # -O3 for maximum performance
    conservativeness       : float = 1.0, # For low VRAM devices, scale batches, num_seqs
    max_logprobs           : int  = 0,
    use_bitsandbytes       : bool = True,
    unsloth_vllm_standby   : bool = False,
    is_vision_model        : bool = False,
    return_args            : bool = False, # Just return args
    max_num_seqs           : int = 256, # how many seqs to process in parallel. 256 / None = pick from free memory
    fp8_mode               : Optional[str] = None,
    max_num_batched_tokens : Optional[int] = None, # chunked prefill budget. None = pick from free memory
    rope_scaling           : Optional[dict] = None, # caller's RoPE scaling, e.g. YaRN past the native window
    speculative_config     : Optional[dict] = None, # vLLM speculative_config, e.g. {"method": "ngram", "num_speculative_tokens": 4}
    expert_parallel        : bool = False,
    tensor_parallel_size   : int = 1, # > 1: one engine sharded over tp torchrun ranks (16-bit only)
):
    # All Unsloth Zoo code licensed under LGPLv3
    # Create vLLM instance
    assert(config is not None)
    assert(type(use_bitsandbytes) is bool)
    assert(conservativeness >= 0.0 and conservativeness <= 1.0)

    # `vllm_version` is only bound inside the module-level find_spec guard, so without
    # vLLM the first Version() read below is a bare NameError.
    if "vllm_version" not in globals():
        raise ImportError(
            "Unsloth: vLLM is required for `load_vllm` / `fast_inference = True` but it "
            "was not installed when unsloth_zoo was imported. Install it with "
            "`pip install vllm` (CUDA only; there is no wheel for arm64/aarch64 as of "
            "this writing) and then RESTART the runtime or kernel: this module binds its "
            "vLLM state at import, so installing into a live session is not enough."
        )

    global _UNSLOTH_FLASHINFER_UNUSABLE, _UNSLOTH_FLASHINFER_BLOCK_OWNERS, _UNSLOTH_SET_V1_RUNNER
    global _UNSLOTH_KEEP_NVFP4_CT_WEIGHTS, _UNSLOTH_NVFP4_DROP_INPUT_SCALES
    _UNSLOTH_FLASHINFER_UNUSABLE = False

    unsloth_vllm_standby = unsloth_vllm_standby or (os.getenv("UNSLOTH_VLLM_STANDBY", "0") != "0")
    # vLLM standby (sleep mode) corrupts the CuMemAllocator sleep/wake cycle for
    # multimodal models (cudaErrorIllegalAddress at empty_cache on the first
    # sleep), regardless of VRAM headroom. Text models are unaffected. Disable
    # standby for vision models; override with UNSLOTH_VLLM_STANDBY_VISION=1.
    # Fall back to the config so the gate still fires if the caller forgot is_vision_model.
    _gate_vision = is_vision_model or hasattr(config, "vision_config")
    if unsloth_vllm_standby and _gate_vision and \
        os.getenv("UNSLOTH_VLLM_STANDBY_VISION", "0") == "0":
        logger.warning(
            "Unsloth: vLLM standby (sleep mode) is unstable for multimodal models; "
            "disabling it for this vision run. Set UNSLOTH_VLLM_STANDBY_VISION=1 to force."
        )
        unsloth_vllm_standby = False
        # Propagate so env-keyed consumers (patch_vllm, the GRPO sleep-mode arg) agree.
        os.environ["UNSLOTH_VLLM_STANDBY"] = "0"
    # This would give the flexibility to override the util we set for standby mode. In some extreme cases, this can be helpful.
    standby_util_override = os.getenv("UNSLOTH_VLLM_STANDBY_UTIL_OVERRIDE", "0") != "0"

    free_memory, total_memory = get_mem_info()
    # If T4 ie 15GB, we use 0.85 since it'll rarely OOM. Other GPUs 0.9
    # L4 with ~22GB seems to work at 0.89 but not 0.9 due to larget cuda graphs/large max num sequences we impose
    total_gb = total_memory/1024/1024/1024
    ten_percent = total_gb * 0.1 # 1.46GB for T4
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"10% of your GPU VRAM = {ten_percent:.2f} GB")
    if Version(vllm_version) < Version("0.11.0"):
        # vllm < 0.11 does not get the 0.95x headroom multiplier below,
        # so use lower targets to prevent std::bad_alloc on L4/A100 with standby mode.
        if   ten_percent >= 9.0: standby_target_gpu_util = 0.9
        elif ten_percent >= 4.0: standby_target_gpu_util = 0.875
        elif ten_percent >= 2.5: standby_target_gpu_util = 0.85
        elif ten_percent >= 2.0: standby_target_gpu_util = 0.825
        elif ten_percent >= 1.4: standby_target_gpu_util = 0.8
        elif ten_percent >= 1.0: standby_target_gpu_util = 0.75
        else: standby_target_gpu_util = 0.7
    else:
        # Standby mode sleep/wake cycle: vLLM reserves (util * 0.95 * total_vram)
        # for KV cache + model weights. The remainder must fit the HF training side
        # (LoRA params, optimizer states, activations, gradient checkpoints).
        # On GPUs with <= 24GB (L4, RTX 4090, etc.), the old 0.875 value left only
        # ~4GB after vLLM's reservation. An 8B model in 4-bit needs ~4-5GB for
        # weights alone, so wake_up(tags=["kv_cache"]) -> create_and_map would fail
        # silently at the CUDA VMM level, producing cudaErrorIllegalAddress.
        # Lowered tiers for <= 24GB GPUs to give ~5GB+ headroom.
        if   ten_percent >= 4.0: standby_target_gpu_util = 0.925
        elif ten_percent >= 2.5: standby_target_gpu_util = 0.9
        elif ten_percent >= 2.0: standby_target_gpu_util = 0.825
        elif ten_percent >= 1.4: standby_target_gpu_util = 0.8
        elif ten_percent >= 1.0: standby_target_gpu_util = 0.775
        else: standby_target_gpu_util = 0.75
        # vLLM >= 0.11.0 uses more VRAM and OOMs; reduce further.
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Decreasing VRAM further since vLLM version >= 0.11.0 uses more")
        standby_target_gpu_util *= 0.95
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Further reduced standby_target_gpu_util = {standby_target_gpu_util:.4f}")
    pass
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"standby_target_gpu_util = {standby_target_gpu_util:.4f}")

    if unsloth_vllm_standby and not standby_util_override:
        if gpu_memory_utilization < standby_target_gpu_util:
            gpu_memory_utilization = standby_target_gpu_util
            print(f"Unsloth: Standby mode is enabled. Changing `gpu_memory_utilization` to {gpu_memory_utilization}.")
        elif gpu_memory_utilization > standby_target_gpu_util:
            print(
                f"Unsloth: Standby mode is enabled. However your setting of `gpu_memory_utilization` will OOM.\n"\
                f"Changing `gpu_memory_utilization` to {standby_target_gpu_util}."
            )
            gpu_memory_utilization = standby_target_gpu_util

    if DEVICE_TYPE == "cuda":
        major_version, minor_version = torch.cuda.get_device_capability(get_target_device())
        if major_version < 7: raise NotImplementedError(
            f"Unsloth: Your GPU is too old for vLLM! vLLM needs compute capability 7.0 or higher, "\
            f"but your GPU has {major_version}.{minor_version}. "\
            f"Use `fast_inference = False` to train and run inference without vLLM."
        )

        # Float8 KV cache only works for 8.0 or higher
        if float8_kv_cache and major_version < 8:
            raise NotImplementedError("Unsloth: Your GPU is too old for float8 KV cache! Set it to False.")

    if hasattr(config, "text_config"):
        mem_config = config.text_config
    else:
        mem_config = config

    # vLLM only allows certain LoRA ranks; round up to a supported one.
    new_max_lora_rank = determine_max_lora_rank(max_lora_rank)
    if new_max_lora_rank != max_lora_rank:
        print(f"Unsloth: Changing the maximum lora rank to {new_max_lora_rank} from {max_lora_rank} for vLLM.")
    max_lora_rank = new_max_lora_rank

    quant_method = get_quant_type(config)
    use_bitsandbytes = use_bitsandbytes or \
        model_name.lower().endswith("-bnb-4bit") or (quant_method == "bitsandbytes")

    # vLLM absent is a different failure with its own message, so say nothing here.
    if use_bitsandbytes and _vllm_bnb is None and importlib.util.find_spec("vllm") and not _ensure_vllm_bnb():
        raise RuntimeError(
            "Unsloth: vLLM >= 0.28 moved bitsandbytes out of tree into vllm-bnb-plugin. "
            "Install it with `pip install vllm-bnb-plugin==0.0.3` to use "
            "load_in_4bit with fast_inference."
            + (f" Details: {_vllm_bnb_error}" if _vllm_bnb_error else "")
        )

    if _is_gemma4_config(config):
        if enable_lora:
            patch_gemma4_vllm_lora_support()
        if use_bitsandbytes:
            patch_gemma4_vllm_k_eq_v_support()
    if enable_lora:
        patch_vllm_stacked_moe_lora(config)
    if is_qwen4_exp_config(config):
        patch_vllm_qwen4_exp(config, enable_lora = enable_lora)

    is_fp8 = "fp8" in model_name.lower() or (quant_method in ("fp8", "fbgemm_fp8"))

    if is_fp8 and DEVICE_TYPE == "cuda":
        major_version, minor_version = torch.cuda.get_device_capability(get_target_device())
        if major_version == 10:
            # DeepGEMM is generally slower than triton for vLLM here.
            # https://x.com/TheZachMueller/status/2024619480580510117?s=20
            os.environ['VLLM_USE_DEEP_GEMM'] = '0'

    assert not (use_bitsandbytes and is_fp8), f'`load_in_4bit` and `load_in_8bit` should be set to false for loading FP8 quantized models with fast inference'

    inkling2_refusal = inkling2_vllm_refusal(config, load_in_4bit = use_bitsandbytes)
    if inkling2_refusal is not None:
        raise NotImplementedError(f"Unsloth: fast_inference = True cannot run Inkling 2: {inkling2_refusal}.")

    dsv41_refusal = deepseek_v41_fast_inference_refusal(config, load_in_4bit = use_bitsandbytes)
    if dsv41_refusal is not None and training:
        raise NotImplementedError(
            f"Unsloth: fast_inference = True cannot share DeepSeek-V4.1 with vLLM: {dsv41_refusal}. "
            "Load a 16-bit (BF16) copy with load_in_4bit = False, or set fast_inference = False."
        )

    fp8_moe = fp8_moe_checkpoint_scheme(config)
    if fp8_moe is not None:
        shareable, reason = fp8_moe
        if shareable and _fp8_experts_class() is None:
            shareable, reason = False, "this transformers has no FP8Experts (transformers >= 5 needed)"
        if not shareable:
            raise NotImplementedError(
                f"Unsloth: fast_inference = True cannot share this FP8 MoE checkpoint's experts with "
                f"training: {reason}. Supported: block FP8 (quant_method = 'fp8', weight_block_size = "
                "[128, 128], dynamic activations). Load the 16-bit (BF16) checkpoint, or set "
                "fast_inference = False."
            )

    # return_args callers (SyntheticDataKit's `vllm serve`) turn every value into a CLI flag with
    # str(), and vLLM parses --speculative-config as JSON, so a dict there kills the server.
    if return_args and (speculative_config not in (None, False) or os.environ.get(_SPECULATIVE_CONFIG_ENV, "").strip()):
        print("Unsloth: speculative_config is not passed on with return_args = True; give it to `vllm serve` directly.")
    user_speculative_config = None if return_args else _vllm_speculative_config(speculative_config, training = training)
    # Resolved first: prefix caching off turns routing replay off, which keeps the speculation.
    enable_prefix_caching = _vllm_prefix_caching(enable_prefix_caching)
    # Routing replay drops speculation Model Runner V2 cannot run; decide that before the draft is charged below.
    if _routing_replay_will_drop_speculation(config, user_speculative_config, enable_prefix_caching) \
            and not (use_async or use_engine):
        method = _speculative_method(user_speculative_config)
        what = "suffix decoding" if method == "suffix" else f"speculative method {method!r}"
        from .routing_replay import ROUTING_REPLAY_ENV
        print(
            f"Unsloth: {what} is off for this engine: vLLM Model Runner V2 does not run it, and "
            f"routing replay ({ROUTING_REPLAY_ENV}=1) needs V2 on this vLLM."
        )
        user_speculative_config = None
    if user_speculative_config is not None and (use_async or use_engine) and _padded_vocab_ids(config):
        # Padded vocabulary rows are masked inside the in-process model under speculation (vLLM rejects logit_bias
        # there); an async / engine-core-process vLLM has no model to patch, so they would stay sampleable.
        raise ValueError(
            "Unsloth: speculative decoding with an async vLLM engine cannot mask this model's padded vocabulary "
            "rows. Use the synchronous engine (use_async = False) or drop speculative_config."
        )

    # A draft model's weights live inside the same gpu_memory_utilization: count them with the target's weights so the
    # KV cache estimate, max_num_seqs and the context-length fit all see them; vLLM's own profile then sizes the real
    # KV cache with both models loaded.
    draft_gb = 0.0
    if user_speculative_config is not None:
        draft_gb = _speculative_draft_gb(user_speculative_config, model_name)
        if draft_gb is None:
            print(
                "Unsloth: could not size the speculative draft model, so its weights are not taken out of the "
                "KV cache estimate; lower gpu_memory_utilization if vLLM runs out of memory."
            )
            draft_gb = 0.0
    draft_rank_gb = _speculative_draft_rank_gb(user_speculative_config, draft_gb, tensor_parallel_size) \
        if draft_gb > 0 else draft_gb

    # The EP engine is data_parallel_size = world size at tp = 1 (see _vllm_expert_parallel_engine_args), and vLLM
    # splits the routed experts over ep = tp * dp ranks, so each rank holds 1 / world size of them.
    expert_parallel_size = 1
    if expert_parallel:
        _ep_launch_info = _torchrun_launch_info()
        if _ep_launch_info is not None: expert_parallel_size = _ep_launch_info[2]
    requested_max_num_batched_tokens = max_num_batched_tokens
    max_num_batched_tokens, approx_max_num_seqs, \
    actual_gpu_memory_utilization, memory_left_for_kv_cache_gb = \
    approximate_vllm_memory_usage(
        mem_config,
        load_in_4bit = use_bitsandbytes,
        load_in_8bit = is_fp8,
        max_seq_length = max_seq_length,
        gpu_memory_utilization = gpu_memory_utilization,
        enable_lora = enable_lora,
        max_lora_rank = max_lora_rank,
        max_loras = max_loras,
        float8_kv_cache = float8_kv_cache,
        account_for_gradients = training,
        weight_bytes = vllm_weights_memory_usage(
            config, load_in_4bit = use_bitsandbytes, load_in_8bit = is_fp8,
            expert_parallel_size = expert_parallel_size,
        ),
        extra_weight_bytes = int(draft_rank_gb * (1024 ** 3)),
        # Sliding layers hold the prefill budget past their window: max(8192, max_seq_length) for vision models.
        max_num_batched_tokens = max(
            8192,
            max_seq_length if is_vision_model else 0,
            int(requested_max_num_batched_tokens or 0),
        ),
        tensor_parallel_size = tensor_parallel_size,
        expert_parallel_size = expert_parallel_size,
        moe_lora_layout = _vllm_moe_lora_layout(config) if enable_lora else None,
    )
    # One external_launcher TP engine schedules on every rank: size it from the rank with the least free VRAM.
    # Each rank keeps its own gpu_memory_utilization; vLLM's profile still sizes the real KV cache.
    _tp_launch_info = None if (return_args or use_async) else _torchrun_launch_info()
    _tp_total_memory = None
    if _tp_launch_info is not None and int(tensor_parallel_size or 1) > 1:
        _tp_total_memory = int(get_mem_info()[1])
        max_num_batched_tokens, approx_max_num_seqs, _kv_left_bytes, _tp_total_memory = _vllm_tp_engine_min(
            _tp_launch_info, tensor_parallel_size,
            (max_num_batched_tokens, approx_max_num_seqs,
             int(memory_left_for_kv_cache_gb * 1024 ** 3), _tp_total_memory),
            explicit = (-1 if max_seq_length is None else max_seq_length, -1 if max_num_seqs is None else max_num_seqs,
                        -1 if requested_max_num_batched_tokens is None else requested_max_num_batched_tokens),
        )
        memory_left_for_kv_cache_gb = _kv_left_bytes / 1024 / 1024 / 1024

    if draft_gb > 0:
        print(
            f"Unsloth: speculative draft weights take {draft_gb:.2f} GB"
            f"{f' ({draft_rank_gb:.2f} GB per rank)' if draft_rank_gb != draft_gb else ''}, leaving about "
            f"{memory_left_for_kv_cache_gb:.2f} GB for vLLM's KV cache."
        )

    # Pre-flight warning: if KV cache headroom is very low with standby mode,
    # warn before LLM() is called (which may crash unrecoverably).
    if memory_left_for_kv_cache_gb < 1.0 and unsloth_vllm_standby:
        print(
            f"Unsloth: WARNING - Only {memory_left_for_kv_cache_gb:.2f} GB estimated for KV cache on your {total_gb:.1f} GB GPU.\n"
            f"This may cause an out-of-memory crash with standby mode. Consider lowering gpu_memory_utilization."
        )

    enable_chunked_prefill = True
    is_mllama = "mllama" in config.model_type
    if is_mllama:
        # chunked prefill is not supported for vLLM V0.
        enable_chunked_prefill = False
        assert not enable_lora, "Unsloth: MLLama does not support LoRA with fast inference"
        assert max_seq_length >= 8192, "Unsloth: MLLama requires max_seq_length >= 8192 for fast inference"

    else:
        max_seq_length = _fit_max_seq_length_to_kv_cache(max_seq_length, max_num_batched_tokens)

    # Get correct dtype
    if DEVICE_TYPE == "cuda" and major_version >= 8: _dtype = torch.bfloat16
    elif DEVICE_TYPE == "hip":
        _dtype = torch.bfloat16
    elif DEVICE_TYPE == "xpu":
        # Judge the XPU the engine is handed below (get_target_device()), not the current one.
        from .device_type import _xpu_bf16_supported
        _dtype = torch.bfloat16 if _xpu_bf16_supported(get_target_device()) else torch.float16
    elif DEVICE_TYPE == "npu" and torch.npu.is_bf16_supported():
        _dtype = torch.bfloat16
    else:
        _dtype = torch.float16
    # XPU runs an explicit bf16 request (emulated if need be), as before the native-bf16 probe.
    _keep_bf16 = False
    if DEVICE_TYPE == "xpu":
        from .device_type import _xpu_keeps_explicit_bf16
        _keep_bf16 = _xpu_keeps_explicit_bf16()
    if dtype == torch.bfloat16 and _dtype == torch.float16 and not _keep_bf16:
        print("Unsloth: We switched to dtype = torch.float16 since your GPU does not support torch.bfloat16")
        dtype = torch.float16
    elif dtype is None:
        dtype = _dtype
        print(f"Unsloth: Using dtype = {dtype} for vLLM.")
    elif dtype == torch.float16 or dtype == torch.bfloat16: pass
    else:
        raise NotImplementedError(f"Unsloth: We do not support dtype = {dtype} yet!")
    if DEVICE_TYPE == "xpu" and dtype == torch.bfloat16:
        # Switch here rather than raise inside vLLM's engine. A loader that still holds bf16 (any
        # released unsloth) is fine: convert_vllm_to_huggingface builds on the fp16 weights vLLM shares.
        from .device_type import _xpu_vllm_refuses_bf16
        if _xpu_vllm_refuses_bf16():
            print("Unsloth: vLLM does not accept torch.bfloat16 on this Intel GPU, so we switched to dtype = torch.float16.")
            dtype = torch.float16

    free_memory, total_memory = get_mem_info()
    if _tp_total_memory is not None: total_memory = _tp_total_memory

    total_memory_gb = round(total_memory / 1024 / 1024 / 1024, 2)

    # Fix up vLLM compute_dtype for bitsandbytes
    BitsAndBytesConfig = patch_vllm_compute_dtype(dtype)
    # The patch is process wide, so every exit restores it, errors in setup
    # included: a later load would otherwise build the Unsloth config
    # subclass with a stale dtype.
    try:

        # Use Flashinfer if possible (not faster for BnB, and seems lower throughput;
        # FP8 Flashinfer may be better).
        # See https://docs.vllm.ai/en/latest/serving/env_vars.html
        # AMD ROCm: FlashInfer requires CUDA nvcc compiler which is not present on ROCm.
        # On AMD, vLLM uses its built-in paged attention instead.
        # Lift a previous call's block first: it hides the package from find_spec too, so
        # nvcc/ninja installed since would otherwise never be re-probed. Not while an
        # engine built under the block is still alive, though: it keeps importing
        # FlashInfer lazily at run time, and this path never reinstates the block on a
        # healthy second load, so lifting it here would strand that engine for good.
        _no_flashinfer = os.environ.get("UNSLOTH_VLLM_NO_FLASHINFER", "0") != "0"
        if not _no_flashinfer and _UNSLOTH_FLASHINFER_BLOCK_OWNERS == 0:
            _unblock_flashinfer_import()
        if _clear_flashinfer_env_on_hip():
            pass
        elif _no_flashinfer:
            # Clear a forced selection even when the package is absent: vLLM's
            # TopKTopPSampler imports flashinfer unguarded, so it would raise, not fall back.
            os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
            if os.environ.get("VLLM_ATTENTION_BACKEND", "") == "FLASHINFER":
                del os.environ["VLLM_ATTENTION_BACKEND"]
            # Skipping our own setup is not enough: vLLM would still select it itself.
            if importlib.util.find_spec("flashinfer") is not None:
                _block_flashinfer_import()
            _UNSLOTH_FLASHINFER_UNUSABLE = True
        elif importlib.util.find_spec("flashinfer"):
            # FlashInfer JIT-compiles CUDA kernels; needs nvcc and ninja. If either
            # is missing, skip it so vLLM falls back to FLASH_ATTN + native sampler.
            _has_nvcc = (
                shutil.which("nvcc") is not None
                or os.path.isfile(os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"))
                or os.path.isfile(os.path.join(os.environ.get("CUDA_PATH", ""), "bin", "nvcc"))
                or os.path.isfile("/usr/local/cuda/bin/nvcc")
            )
            _has_ninja = shutil.which("ninja") is not None
            # Compiling is not the same as linking; see _can_link_libcuda.
            _can_link = _can_link_libcuda()

            if not _has_nvcc or not _has_ninja or not _can_link:
                _missing = []
                if not _has_nvcc:  _missing.append("nvcc (CUDA compiler)")
                if not _has_ninja: _missing.append("ninja (build tool)")
                if not _can_link:  _missing.append("libcuda.so (the CUDA driver stub that -lcuda needs)")
                print(
                    f"Unsloth: FlashInfer requires JIT compilation but {' and '.join(_missing)} "
                    f"{'is' if len(_missing) == 1 else 'are'} not found.\n"
                    f"  vLLM will use FLASH_ATTN attention + PyTorch sampler instead (works fine).\n"
                    f"  To enable FlashInfer, install the missing tools:\n"
                    f"    nvcc  - install the CUDA toolkit or set CUDA_HOME to your CUDA installation\n"
                    f"    ninja - pip install ninja\n"
                    f"    libcuda.so - this image has the CUDA runtime but not the driver stub.\n"
                    f"      Install cuda-compat / the CUDA toolkit's stubs, or point LIBRARY_PATH\n"
                    f"      at a directory containing libcuda.so (a symlink to libcuda.so.1 or to\n"
                    f"      /usr/local/cuda/compat/libcuda.so is enough).\n"
                    f"  Installing the missing tools and calling again in the same session is\n"
                    f"  enough: this probe re-runs on every load_vllm call.\n"
                    f"  To silence this warning: set UNSLOTH_VLLM_NO_FLASHINFER=1"
                )
                # Clearing the env vars does not steer vLLM: VLLM_ATTENTION_BACKEND is gone
                # from envs.py by 0.29, and FLASHINFER is still first in the sm_100 default
                # list. Hiding the import is what makes has_flashinfer() report it absent.
                # Deliberately NOT setting UNSLOTH_VLLM_NO_FLASHINFER: it is a user facing
                # knob, it leaks into worker subprocesses and the diagnostics below, and the
                # next call re-probes anyway.
                os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
                if os.environ.get("VLLM_ATTENTION_BACKEND", "") == "FLASHINFER":
                    del os.environ["VLLM_ATTENTION_BACKEND"]
                # Deliberately not lifted after backend selection: vLLM also imports
                # FlashInfer lazily at run time, well after the engine is built.
                _block_flashinfer_import()
                _UNSLOTH_FLASHINFER_UNUSABLE = True
            else:
                # FLASHINFER unsupported by some models (e.g. Qwen3-VL, Qwen2-VL)
                if "VLLM_ATTENTION_BACKEND" in os.environ and os.environ["VLLM_ATTENTION_BACKEND"] == "":
                    del os.environ["VLLM_ATTENTION_BACKEND"]
                elif not vllm_supports_flashinfer(config):
                    if os.environ.get("VLLM_ATTENTION_BACKEND", "") == "FLASHINFER":
                        print(f"Unsloth: `{model_name} does not support `VLLM_ATTENTION_BACKEND==FLASHINFER`. Will disable")
                    if "VLLM_ATTENTION_BACKEND" in os.environ:
                        del os.environ["VLLM_ATTENTION_BACKEND"]
                elif os.environ.get("VLLM_ATTENTION_BACKEND", "") not in (
                    "", os.environ.get("_UNSLOTH_AUTO_VLLM_ATTENTION_BACKEND", ""),
                ):
                    pass  # The user's choice (a value an earlier Unsloth load set is re-decided below)
                elif not _vllm_flashinfer_head_size_ok(config):
                    # Left unset: vLLM picks a fitting backend. Drop a FLASHINFER an earlier load in this process set.
                    if os.environ.get("_UNSLOTH_AUTO_VLLM_ATTENTION_BACKEND", "") != "":
                        os.environ.pop("VLLM_ATTENTION_BACKEND", None)
                        os.environ.pop("_UNSLOTH_AUTO_VLLM_ATTENTION_BACKEND", None)
                elif not use_bitsandbytes and major_version >= 8:
                    # Allowed: FLASHINFER, TORCH_SDPA, FLASH_ATTN, XFORMERS, ROCM_FLASH
                    os.environ["VLLM_ATTENTION_BACKEND"] = "FLASHINFER"
                    os.environ["_UNSLOTH_AUTO_VLLM_ATTENTION_BACKEND"] = "FLASHINFER"
                elif Version(vllm_version) >= Version("0.11.0"):
                    # On 0.11.0, Flashinfer also works!
                    os.environ["VLLM_ATTENTION_BACKEND"] = "FLASHINFER"
                    os.environ["_UNSLOTH_AUTO_VLLM_ATTENTION_BACKEND"] = "FLASHINFER"

                # Flashinfer sampler maybe makes it somewhat faster on newer GPUs
                # Tesla T4 is 280 tok/s vs 330 tok/s
                if major_version >= 8 and Version(vllm_version) < Version("0.21.0"):
                    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "1"
                elif Version(vllm_version) >= Version("0.21.0"):
                    # vLLM 0.21+ defaults it on where supported. Forcing it raises where vLLM's own checks say no: sm_75,
                    # GPUs with 16 or fewer SMs, or (0.35+) no nvcc under CUDA_HOME / ninja when vLLM was imported.
                    os.environ.pop("VLLM_USE_FLASHINFER_SAMPLER", None)
                elif Version(vllm_version) >= Version("0.11.0"):
                    # On 0.11.0, Flashinfer also works!
                    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "1"
                else:
                    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
                # os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
        else:
            # Not installed, but an inherited forced selection still has to go.
            os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
            if os.environ.get("VLLM_ATTENTION_BACKEND", "") == "FLASHINFER":
                del os.environ["VLLM_ATTENTION_BACKEND"]
        pass

        # Use VLLM_USE_V1 for vllm >= 0.7.4 and CUDA >= 8.0
        # [FAILS] for bitsandbytes - https://github.com/unslothai/unsloth/issues/2102
        # if importlib.util.find_spec("vllm") and (major_version >= 8):
        #     from importlib.metadata import version as importlib_version
        #     from packaging.version import Version
        #     if Version(importlib_version("vllm")) > Version("0.7.3"):
        #         os.environ["VLLM_USE_V1"] = "1"
        # pass

        from vllm import LLM, LLMEngine, AsyncLLMEngine, EngineArgs, AsyncEngineArgs

        # max_num_seqs = sequences processed in parallel (vLLM default 256; we use
        # 64 on smaller GPUs). max_batched_tokens scales 4096 -> 8192 small -> large.
        """
        Benchmarks for max_batched_tokens, max_num_seqs
        Around after max_num_seqs>=64, we see linear increase in memory usage.
        | max_model_len | max_batched_tokens | max_num_seqs | Profiling Time | Non-KV Memory | Torch Peak | Non-Torch Forward | Weights |
        |--------------:|-------------------:|-------------:|---------------:|--------------:|-----------:|------------------:|--------:|
        | 2048          | 2048               | 8            | 11.18s         | 7.87GiB       | 0.18GiB    | 0.13GiB           | 7.56GiB |
        | 4096          | 4096               | 8            | 10.87s         | 8.01GiB       | 0.32GiB    | 0.13GiB           | 7.56GiB |
        | 8192          | 8192               | 8            | 11.24s         | 8.31GiB       | 0.62GiB    | 0.13GiB           | 7.56GiB |
        | 8192          | 8192               | 16           | 11.48s         | 8.31GiB       | 0.62GiB    | 0.13GiB           | 7.56GiB |
        | 8192          | 8192               | 32           | 11.09s         | 8.31GiB       | 0.62GiB    | 0.13GiB           | 7.56GiB |
        | 8192          | 8192               | 64           | 11.09s         | 8.31GiB       | 0.62GiB    | 0.13GiB           | 7.56GiB |
        | 8192          | 8192               | 128          | 11.38s         | 8.45GiB       | 0.76GiB    | 0.13GiB           | 7.56GiB |
        | 8192          | 8192               | 256          | 11.84s         | 9.14GiB       | 1.45GiB    | 0.13GiB           | 7.56GiB |
        | 8192          | 8192               | 512          | 11.50s         | 10.52GiB      | 2.83GiB    | 0.13GiB           | 7.56GiB |
        | 8192          | 8192               | 1024         | 11.03s         | 13.28GiB      | 5.59GiB    | 0.13GiB           | 7.56GiB |
        | 8192          | 8192               | 2048         | 11.63s         | 18.80GiB      | 11.11GiB   | 0.13GiB           | 7.56GiB |
        | 16384         | 16384              | 8            | 11.21s         | 8.89GiB       | 1.20GiB    | 0.13GiB           | 7.56GiB |
        | 32768         | 32768              | 8            | 11.27s         | 10.07GiB      | 2.38GiB    | 0.13GiB           | 7.56GiB |
        """
        # Full-length sequences the estimated KV cache holds (KV tokens / max_seq_length), from the estimate above.
        kv_max_num_seqs = approx_max_num_seqs
        approx_max_num_seqs = max_num_seqs # vLLM default is 256
        max_num_batched_tokens = 2048 # vLLM default
        _table_tuple = _vllm_scheduler_table(memory_left_for_kv_cache_gb)
        if _table_tuple is not None: max_num_batched_tokens, approx_max_num_seqs = _table_tuple

        # 256 is the signature default, so only another value is an explicit request (as for vision).
        explicit_max_num_seqs = max_num_seqs not in (None, 256)
        if explicit_max_num_seqs: approx_max_num_seqs = max(int(max_num_seqs), 1)

        if requested_max_num_batched_tokens is not None:
            max_num_batched_tokens = max(int(requested_max_num_batched_tokens), 1)

        vision_seq_cap = None
        if is_vision_model:
            # One image is ~6404 tokens (Llama 3.2) / ~16Ki (qwen 2.5 VL); leave room for text.
            if requested_max_num_batched_tokens is None:
                max_num_batched_tokens = max(8192, max_seq_length)
            approx_max_num_seqs = vision_max_num_seqs(
                approx_max_num_seqs, max_num_seqs, config, max_num_batched_tokens,
                memory_left_for_kv_cache_gb, vllm_version,
            )
            if max_num_seqs not in (None, 256):
                print(f'Unsloth: Vision model detected, honoring max_num_seqs = {max_num_seqs}')
            else:
                vision_seq_cap = approx_max_num_seqs
                print(f'Unsloth: Vision model detected, setting approx_max_num_seqs to {approx_max_num_seqs}')

        # vLLM only rejects a budget under max_model_len when it cannot chunk. A
        # blanket floor instead would disable chunking for text models.
        if not enable_chunked_prefill:
            max_num_batched_tokens = max(max_num_batched_tokens, max_seq_length)

        if not explicit_max_num_seqs:
            if float8_kv_cache: approx_max_num_seqs = int(approx_max_num_seqs * 1.05)

            approx_max_num_seqs = int(approx_max_num_seqs * conservativeness)
            approx_max_num_seqs = max(approx_max_num_seqs, 1)
            if vision_seq_cap is not None:
                approx_max_num_seqs = min(approx_max_num_seqs, vision_seq_cap)

        # Larger warmup batches crash Gemma-4 on B200 (illegal memory access, plain vLLM too).
        reachable_tokens = approx_max_num_seqs * max_seq_length
        if max_num_batched_tokens > reachable_tokens and requested_max_num_batched_tokens is None:
            max_num_batched_tokens = reachable_tokens
        if max_num_batched_tokens < approx_max_num_seqs:
            if requested_max_num_batched_tokens is None:
                max_num_batched_tokens = approx_max_num_seqs
            elif not explicit_max_num_seqs:
                approx_max_num_seqs = max_num_batched_tokens

        # Everything above sized from the table value; only max_num_seqs itself is raised to what the KV cache holds.
        table_max_num_seqs = approx_max_num_seqs
        # Speculation sizes its own decode graphs from max_num_seqs x (k + 1), which a table-sized pin would cut.
        if not explicit_max_num_seqs and not is_vision_model and user_speculative_config is None:
            approx_max_num_seqs = min(
                _kv_sized_max_num_seqs(approx_max_num_seqs, kv_max_num_seqs, mem_config),
                max(int(max_num_batched_tokens), table_max_num_seqs),
            )

        # Check max RAM usage for vLLM (swap space) default is 4GB
        memory = psutil.virtual_memory()
        RAM_GB = memory.available / 1024 / 1024 / 1024
        swap_space = 4
        if   RAM_GB <= 4:  swap_space = 0
        elif RAM_GB <= 8:  swap_space = 0
        elif RAM_GB <= 12: swap_space = 0
        elif RAM_GB <= 16: swap_space = 0
        elif RAM_GB <= 24: swap_space = 2
        elif RAM_GB <= 48: swap_space = 4
        else: swap_space = 6

        if DEVICE_TYPE == "xpu":
            platform = "Intel GPU"
            gpu_eu_count = torch.xpu.get_device_properties(0).gpu_eu_count
            message = f"{platform} has eu:{gpu_eu_count}"
        elif DEVICE_TYPE == "npu":
            platform = "Ascend NPU"
            message = f"{platform} {torch.npu.get_device_name(0)}"
        else:
            platform = "CUDA"
            major_version, minor_version = torch.cuda.get_device_capability(get_target_device())
            message = f"{platform} compute capability {major_version}.{minor_version}"
        pass

        # Get device as well
        device = get_target_device()

        # vLLM >= 0.19.0 ships a piecewise graph-partition pass (`_decompose_size_nodes`,
        # vllm-project/vllm#36038) that crashes on Unsloth's LoRA graph under
        # compilation_config=3: "Tried to erase Node size_N but it still had N users".
        # Root cause: the pass fails to rewire `size` nodes nested inside a `slice(...)`
        # object (from the stock LoRA punica `token_lora_mapping[:x.size(0)]` slicing).
        # `_install_vllm_decompose_size_nodes_fix` monkeypatches a corrected pass (matching
        # upstream vllm-project/vllm#42543) so CUDA graphs (compilation_config=3) work with
        # LoRA. If the pass is not present (older/newer vLLM), we fall back to
        # compilation_config=2 (skips piecewise splitting; no CUDA graphs but no crash).
        # Set UNSLOTH_VLLM_PIECEWISE_COMPILE=1 to force compilation_config=3 without the fix
        # (e.g. once vLLM ships the fix upstream), or UNSLOTH_VLLM_DECOMPOSE_SIZE_FIX=0 to
        # disable the Unsloth-side monkeypatch and take the compilation_config=2 fallback.
        native_fp8 = None
        torchao_fp8 = False
        if fp8_mode is not None and Version(vllm_version) >= Version("0.12.0"):
            native_fp8 = _get_vllm_online_fp8_quantization(fp8_mode)
            torchao_fp8 = native_fp8 is None
        elif _fp8_bf16_tail_fraction() > 0:
            print(
                "Unsloth: UNSLOTH_FP8_BF16_TAIL is ignored: it only applies when vLLM quantizes a 16-bit "
                "checkpoint online (load_in_fp8 on vLLM >= 0.12). A pre-quantized FP8 repo the name mapped "
                "to keeps its own layers; pass use_exact_model_name = True with the 16-bit repo instead."
            )

        if compilation_config == 3 and os.environ.get("UNSLOTH_VLLM_PIECEWISE_COMPILE", "0") != "1":
            install_fix = os.environ.get("UNSLOTH_VLLM_DECOMPOSE_SIZE_FIX", "1") != "0"
            fixed = False
            if install_fix:
                try:
                    fixed = _install_vllm_decompose_size_nodes_fix()
                except Exception as e:
                    print(f"Unsloth: Failed installing piecewise-compile LoRA fix: {e}")
                    fixed = False
            if fixed:
                print(
                    "Unsloth: Patched vLLM's piecewise graph-partition pass so "
                    "compilation_config=3 (CUDA graphs) works with LoRA."
                )
            else:
                try:
                    import vllm.compilation.backends as _vllm_backends
                    has_pass = hasattr(_vllm_backends, "_decompose_size_nodes")
                except Exception:
                    has_pass = False
                if has_pass:
                    print(
                        "Unsloth: This vLLM's piecewise compile is incompatible with LoRA "
                        "(compilation_config=3); using compilation_config=2 instead. "
                        "Set UNSLOTH_VLLM_PIECEWISE_COMPILE=1 to override."
                    )
                    compilation_config = 2

        if compilation_config == 3:
            try:
                from vllm.config import CompilationConfig

                # Torch versions >= 2.9.0 or vllm_version > 0.11.0
                if Version(vllm_version) > Version("0.11.0") or Version(torch_version) > Version("2.9.0"):
                    cudagraphs = False # Weirdly if we set it to True, we get
                    # [rank0]: RuntimeError: These storage data ptrs are not allocated in pool (0, 2) but should be {612290048}
                    combo_kernels = True # Latest works now only on Llama it seems
                    if total_memory_gb <= 70:
                        combo_kernels = False # Too slow on less than 80GB GPUs
                    # We still see
                    # AttributeError: 'NullKernelHandler' object has no attribute 'index_to_str'
                    # Try unsloth/gemma-3-4b-it
                    combo_kernels = False
                else:
                    cudagraphs = True
                    combo_kernels = False

                compile_flags = dict(
                    level = 3,
                    backend = "inductor",
                    # cache_dir = "unsloth_compiled_vllm_cache", # Pytorch fails to load from cache
                    # compile_sizes = [1, 2, 4, 8, 16],
                    # cudagraph_capture_sizes = [1, 2, 4, 8, 16],
                    # max_capture_size = 16,
                    cudagraph_num_of_warmups = 1,
                    full_cuda_graph = True,
                    use_cudagraph = True,
                    use_inductor = True,
                    inductor_compile_config = get_torch_compile_options(
                        epilogue_fusion = True,
                        max_autotune = False, # Too slow
                        shape_padding = True,
                        debug = False,
                        cudagraphs = cudagraphs,
                        coordinate_descent_tuning = False, # Too slow
                        logging = True, # Enable compile logs
                        combo_kernels = combo_kernels,
                        group_fusion = True,
                        memory_planning = True,
                        use_block_ptr = True,

                        multi_kernel = False, # RuntimeError: name 'multi_kernel_0' is not defined
                        # [rank0]: TypeError: 'NoneType' object does not support the context manager protocol
                    )
                )
                # Persistent TMA specializes torchao _scaled_mm graphs ("Constraints violated (input_ids, positions)").
                if torchao_fp8:
                    compile_flags["inductor_compile_config"].pop("triton.enable_persistent_tma_matmul", None)
                good_keys = inspect.signature(CompilationConfig).parameters.keys()
                # Use new cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE mode for maximum performance
                # See https://docs.vllm.ai/en/v0.10.2/api/vllm/config/compilation.html#vllm.config.compilation.CUDAGraphMode
                if "cudagraph_mode" in good_keys:
                    try:
                        from vllm.config import CUDAGraphMode
                        compile_flags["cudagraph_mode"] = CUDAGraphMode.FULL_AND_PIECEWISE
                        del compile_flags["full_cuda_graph"]
                    except Exception as e:
                        print("Unsloth: Failed getting `from vllm.config import CUDAGraphMode` and `CUDAGraphMode.FULL_AND_PIECEWISE`")
                else:
                    print("Unsloth: `cudagraph_mode` is not in `from vllm.config import CompilationConfig`")
                # A KV-sized max_num_seqs keeps the CUDA graphs the table value would capture (vLLM's default is
                # 2 x max_num_seqs): wider capture costs engine init time and KV memory on every run.
                if approx_max_num_seqs > table_max_num_seqs and "max_cudagraph_capture_size" in good_keys:
                    compile_flags["max_cudagraph_capture_size"] = _table_cudagraph_capture_size(table_max_num_seqs)
                old_keys = list(compile_flags.keys())
                for key in old_keys:
                    if key not in good_keys:
                        del compile_flags[key]
                        print(f"Unsloth: Not an error, but `{key}` is not supported in vLLM.config.CompilationConfig. Skipping.")
                    pass
                pass
                compilation_config = CompilationConfig(**compile_flags)
            except Exception as e:
                print(f"Unsloth: FAILED getting compilation_config with error = {str(e)}")
        pass

        # The KV-sized max_num_seqs only stands when the CUDA graph capture range is pinned to the table's.
        if approx_max_num_seqs > table_max_num_seqs and not _cudagraph_capture_pinned(
            compilation_config, table_max_num_seqs, enforce_eager):
            approx_max_num_seqs = table_max_num_seqs
        engine_args = dict(
            model                  = model_name,
            gpu_memory_utilization = actual_gpu_memory_utilization,
            max_model_len          = max_seq_length,
            quantization           = "bitsandbytes" if use_bitsandbytes else None,
            load_format            = "bitsandbytes" if use_bitsandbytes else "auto",
            kv_cache_dtype         = "fp8" if float8_kv_cache else "auto",
            dtype                  = dtype,

            max_num_batched_tokens = max_num_batched_tokens,
            max_num_seqs           = approx_max_num_seqs, # vLLM default uses 256 -> reduce if OOM
            # Disallow logprobs being returned, except the top-k head score centering records.
            max_logprobs           = max(int(max_logprobs or 0), _score_centering_k()),
            # Match TRL when reusing this engine for RL, including temperature scaling.
            logprobs_mode          = "processed_logprobs" if training else "raw_logprobs",
            seed                   = random_state, # Default is 0

            # lora_extra_vocab_size = 0, # Breaks vLLM so we leave it as 256
            enable_lora            = enable_lora,
            max_lora_rank          = max_lora_rank,
            max_loras              = max_loras,

            disable_log_stats      = disable_log_stats,
            enable_prefix_caching  = enable_prefix_caching,
            enable_chunked_prefill = enable_chunked_prefill, # LoRA fails with chunked prefill as at Feb 2025
            # max_seq_len_to_capture fails for V1
            # max_seq_len_to_capture = min(8192, max_seq_length + 256), # Default is 8192 for CUDAGraphs
            compilation_config     = compilation_config, # 0, 1, 2, 3
            enforce_eager          = enforce_eager,
            swap_space             = swap_space, # Low memory devices like Colab (13GB) default 4GB
            device                 = device,
            # New vLLM versions need to pass this in!
            # worker_extension_cls   = "unsloth_zoo.vllm_rlhf_utils.ColocateWorkerExtension",
            enable_sleep_mode      = unsloth_vllm_standby,
        )
        engine_args.update(_get_multimodal_engine_args(config, is_vision_model))
        # Not for return_args (`vllm serve`): its CLI drops False values such as async_scheduling.
        # True while moe_backend = "triton" is only for routing replay's capture hook.
        replay_moe_pin = False
        if not use_async and not use_engine and not return_args:
            from .routing_replay import routing_replay_engine_args
            replay_engine_args = routing_replay_engine_args(config)
            engine_args.update(replay_engine_args)
            replay_moe_pin = "moe_backend" in replay_engine_args
        if fp8_moe is not None:
            # Only the Triton FP8 MoE kernel keeps the expert layout training aliases.
            engine_args["moe_backend"] = "triton"
            replay_moe_pin = False
        if (enable_lora and not use_async and not use_engine and not use_bitsandbytes and not is_fp8
                and not expert_parallel and int(tensor_parallel_size or 1) == 1
                and _merged_rollout_mode() == "attention"):
            # Attention is folded, so vLLM wraps only the rest: no punica kernels on attention.
            # vLLM < 0.20 lacks the arg and the filter below drops it (still exact, just no gain).
            engine_args["lora_target_modules"] = list(_MERGED_ROLLOUT_PUNICA_MODULES)
        if _is_gemma4_config(config) and use_bitsandbytes:
            gemma4_bnb_quantization_config = _get_gemma4_bnb_skip_module_aliases(
                getattr(config, "quantization_config", None)
            )
            if gemma4_bnb_quantization_config is not None:
                engine_args["hf_overrides"] = {
                    **engine_args.get("hf_overrides", {}),
                    "quantization_config": gemma4_bnb_quantization_config,
                }

        # [[CRITICAL for RL on policy]]
        # Pre-Hopper cascade attention is wrong until vllm-project/flash-attention#87, first pinned by vLLM 0.11.1.
        # Judge the engine's card: outside torchrun vLLM's worker runs on ordinal 0 whatever card is current.
        if DEVICE_TYPE == "cuda":
            major_version, minor_version = torch.cuda.get_device_capability(get_target_device())
            if _vllm_cascade_attn_needs_disable(vllm_version, major_version):
                engine_args["disable_cascade_attn"] = True
                print("Unsloth: Disabling cascade attention in vLLM to allow for better on policy RL!")

            # FlashInfer has a bug with block_size=16 and head_dim>=256 on Blackwell (SM100+).
            # https://github.com/flashinfer-ai/flashinfer/issues/1993
            # vLLM defaults block_size to 16 on CUDA, which triggers an assertion.
            # Affects any model with head_dim>=256 (gemma, gemma2, gemma3, qwen3_next, etc).
            if major_version >= 10:
                _text_config = getattr(config, "text_config", config)
                _head_dim = _config_get(_text_config, "head_dim")
                # DeepSeek-V4.1's sparse MLA backends pick their own block size (128) and refuse 32.
                if _head_dim is not None and _head_dim >= 256 and not is_deepseek_v41_config(config):
                    engine_args["block_size"] = 32
                    logger.info(f"Unsloth: Setting vLLM block_size=32 for head_dim={_head_dim} to avoid FlashInfer bug on Blackwell.")
        pass

        # On-the-fly quantization (vLLM >= 0.12.0); older versions quantize offline.
        # https://github.com/vllm-project/vllm/pull/23014
        # Prefer vLLM native online FP8, torchao fallback; MoE routers / experts stay 16-bit.
        if fp8_mode is not None and Version(vllm_version) >= Version("0.12.0"):
            if native_fp8 is not None:
                engine_args["quantization"] = native_fp8
                online_ignore = list(_vllm_online_fp8_moe_ignore(config) or [])
                tail_ignore = _vllm_online_fp8_bf16_tail_ignore(config)
                if tail_ignore:
                    tail = _fp8_bf16_tail_layers(config, _fp8_bf16_tail_fraction())
                    print(
                        f"Unsloth: UNSLOTH_FP8_BF16_TAIL keeps decoder layers {tail[0]}-{tail[-1]} and any "
                        "MoE shared experts in 16-bit for both vLLM and training."
                    )
                    online_ignore += tail_ignore
                if online_ignore:
                    engine_args["quantization_config"] = {"ignore": online_ignore}
            else:
                if _fp8_bf16_tail_fraction() > 0:
                    print(
                        "Unsloth: UNSLOTH_FP8_BF16_TAIL needs vLLM's native online FP8 (vLLM >= 0.24 for "
                        "row-wise); the torchao fallback quantizes every layer, so it is ignored here."
                    )
                from torchao.core.config import config_to_dict
                torchao_config = _get_torchao_fp8_config(fp8_mode)
                hf_overrides = {
                    "quantization_config_dict_json": json.dumps(config_to_dict(torchao_config)),
                }
                engine_args["quantization"] = "torchao"
                engine_args["hf_overrides"] = {**engine_args.get("hf_overrides", {}), **hf_overrides}

        # NVFP4 compressed-tensors: roll out W4A16 like the trainer (UNSLOTH_VLLM_NVFP4_A16=0 keeps W4A4), and keep
        # the compressed-tensors weights at load so the training model shares them instead of loading them again.
        # Not for return_args (`vllm serve`) or use_async (AsyncLLMEngine runs its core in a spawned process): the
        # hooks below live in this process only, so a separate engine keeps the checkpoint's own W4A4 config (its
        # input_global_scale tensors would have nowhere to load), and training cannot share its weights anyway.
        if _ct_nvfp4_groups(config) and not (return_args or use_async):
            text_config = getattr(config, "text_config", None) or config
            if any(_config_get(text_config, k) for k in ("num_experts", "num_local_experts", "n_routed_experts")):
                # vLLM's NVFP4 MoE methods repack the experts and nothing hands them to training yet.
                raise NotImplementedError(
                    "Unsloth: fast_inference = True does not support NVFP4 compressed-tensors MoE checkpoints yet. "
                    "Set fast_inference = False to train it, or load the 16-bit (BF16) checkpoint."
                )
            if not _patch_vllm_nvfp4_keep_compressed_tensors_weights():
                raise NotImplementedError(
                    "Unsloth: fast_inference with an NVFP4 compressed-tensors checkpoint needs vLLM's "
                    "CompressedTensorsW4A4Fp4 scheme, which this vLLM does not have. Upgrade vLLM or set "
                    "fast_inference = False."
                )
            _UNSLOTH_KEEP_NVFP4_CT_WEIGHTS = True
            a16_quantization_config = _vllm_nvfp4_a16_quantization_config(config)
            if a16_quantization_config is not None:
                _UNSLOTH_NVFP4_DROP_INPUT_SCALES = True
                engine_args["hf_overrides"] = {
                    **engine_args.get("hf_overrides", {}), "quantization_config": a16_quantization_config,
                }
                print(
                    "Unsloth: vLLM runs this NVFP4 checkpoint W4A16 (bf16 activations) like training does. "
                    "Set UNSLOTH_VLLM_NVFP4_A16=0 to keep its NVFP4 activations (W4A4)."
                )

        # vLLM reads config.json itself, so the caller's RoPE scaling only reaches it as an
        # override; without it positions past the native window index out of the cos/sin cache.
        if rope_scaling:
            rope_overrides = {"rope_scaling": dict(rope_scaling)}
            # Newer vLLM reads a YaRN max_position_embeddings as already scaled, so raise it to
            # max_seq_length when the scaled window covers it; else VLLM_ALLOW_LONG_MAX_MODEL_LEN.
            native_max = getattr(getattr(config, "text_config", config), "max_position_embeddings", None)
            original_max = rope_scaling.get("original_max_position_embeddings", None)
            factor = rope_scaling.get("factor", None)
            if native_max and original_max and factor and native_max < max_seq_length <= original_max * factor:
                rope_overrides["max_position_embeddings"] = max_seq_length
            engine_args["hf_overrides"] = {**engine_args.get("hf_overrides", {}), **rope_overrides}

        pre_speculation_sizes = None
        if user_speculative_config is not None:
            # Before the LoRA depth probe below, which would fail on the same draft with a vaguer error.
            check_qwen4_moe_speculative(config, user_speculative_config)
            spec_what = "suffix decoding" if user_speculative_config.get("method", None) == "suffix" \
                else "speculative decoding"
            pre_speculation_sizes = (
                approx_max_num_seqs, max_num_batched_tokens,
                engine_args.get("max_num_seqs"), engine_args.get("max_num_batched_tokens"),
            )
            if use_bitsandbytes and user_speculative_config.get("method", None) in ("eagle", "eagle3", "draft_model") \
                    and user_speculative_config.get("draft_load_config", None) is None:
                # vLLM loads the draft with the target's load config when draft_load_config is unset, i.e. the
                # bitsandbytes loader of a QLoRA target, which a 16-bit draft checkpoint fails.
                from vllm.config import LoadConfig
                user_speculative_config = {**user_speculative_config, "draft_load_config": LoadConfig(load_format = "auto")}
                print("Unsloth: the speculative draft loads with vLLM's default loader, not the target's bitsandbytes one.")
            engine_args["speculative_config"] = user_speculative_config
            if enable_lora:
                user_speculative_config = _resolve_speculative_depth(
                    engine_args, AsyncEngineArgs if use_async else EngineArgs,
                )
                fitted_max_num_seqs = _fit_max_num_seqs_to_speculation(
                    engine_args["max_num_seqs"], engine_args["max_num_batched_tokens"], user_speculative_config,
                )
                if fitted_max_num_seqs < engine_args["max_num_seqs"]:
                    print(
                        f"Unsloth: Lowering vLLM max_num_seqs from {engine_args['max_num_seqs']} to "
                        f"{fitted_max_num_seqs} so LoRA fits the {spec_what} lookahead."
                    )
                    approx_max_num_seqs = fitted_max_num_seqs
                    engine_args["max_num_seqs"] = fitted_max_num_seqs
                fitted_max_num_batched_tokens = _fit_max_num_batched_tokens_to_speculation(
                    engine_args["max_num_seqs"], engine_args["max_num_batched_tokens"], user_speculative_config,
                )
                if fitted_max_num_batched_tokens > engine_args["max_num_batched_tokens"]:
                    print(
                        f"Unsloth: Raising vLLM max_num_batched_tokens from {engine_args['max_num_batched_tokens']} "
                        f"to {fitted_max_num_batched_tokens} so one LoRA sequence fits the {spec_what} lookahead."
                    )
                    max_num_batched_tokens = fitted_max_num_batched_tokens
                    engine_args["max_num_batched_tokens"] = fitted_max_num_batched_tokens
            if _speculative_config_has_secret(user_speculative_config):
                _patch_vllm_log_non_default_args()
            print(
                f"Unsloth: vLLM uses {spec_what} for generation with speculative_config = "
                f"{_redact_speculative_config(user_speculative_config)}."
            )
            if training:
                # GRPO notebooks pass min_p = 0.1, which vLLM 0.34 refuses with speculation on.
                print(
                    "Unsloth: speculative decoding does not support min_p or logit_bias, so set min_p = 0.0 in "
                    "GRPOConfig(vllm_sampling_params = SamplingParams(...)). The rollouts stay exact: draft tokens "
                    "are accepted by rejection sampling."
                )
        # Same str() problem for return_args: vLLM json-parses --hf-overrides, and a `vllm serve`
        # has no trainer whose logprobs the fp32 head would have to match.
        fp32_head_overrides = {} if return_args else _vllm_fp32_lm_head_overrides(training)
        if fp32_head_overrides:
            engine_args["hf_overrides"] = {**engine_args.get("hf_overrides", {}), **fp32_head_overrides}
            if _fp32_lm_head_requested():
                print("Unsloth: vLLM computes rollout logits with an fp32 lm_head (UNSLOTH_VLLM_FP32_LM_HEAD=1).")
                _warn_fp32_lm_head_set_late()
            else:
                print(
                    "Unsloth: vLLM computes rollout logits with an fp32 lm_head to match the trainer's logprobs "
                    "(UNSLOTH_VLLM_FP32_LM_HEAD=0 turns it off)."
                )

        # Pin the backend for the worker, which the sys.modules block only reaches under
        # fork. An explicit backend is a HARD pin: cuda.py raises "Selected backend ... is
        # not valid for this configuration" instead of falling through, and FLASH_ATTN
        # declares supports_compute_capability() >= (8, 0). So pinning it on Turing (T4,
        # 7.5) or Volta (V100, 7.0) turns a working XFORMERS run into a startup error, and
        # it is not an XPU backend at all. Restrict the pin to CUDA sm_80+, which covers
        # the Blackwell case this exists for; everywhere else the sys.modules block still
        # applies and vLLM picks its own compatible fallback.
        # The engine arg is the only exclusion that survives into a spawned EngineCore:
        # the sys.modules block is not inherited under spawn, so a worker with no explicit
        # backend re-probes the installed package and can pick a FlashInfer one again.
        # Dropping the arg for MLA would therefore reintroduce the original failure, so
        # MLA gets an MLA backend rather than nothing. TRITON_MLA is the right choice:
        # it is pure Triton, needs no nvcc/ninja/libcuda, its
        # supports_compute_capability() returns True unconditionally, and it is the last
        # entry in the MLA priority list, which is exactly what vLLM would fall back to
        # once the FlashInfer-backed ones are excluded.
        if _config_has_gdn_layers(config) and "gdn_prefill_backend" not in engine_args:
            gdn_mismatch = _flashinfer_gdn_prefill_mismatch()
            if gdn_mismatch is not None:
                print(f"Unsloth: vLLM GDN prefill uses Triton since {gdn_mismatch}.")
                engine_args["gdn_prefill_backend"] = "triton"
        if _UNSLOTH_FLASHINFER_UNUSABLE:
            if _config_uses_mla(config):
                engine_args["attention_backend"] = "TRITON_MLA"
            elif str(engine_args.get("kv_cache_dtype", "auto")).startswith("fp8") and (
                fp8_backend := _fp8_kv_flashinfer_free_backend(engine_args["kv_cache_dtype"])
            ) is not None:
                engine_args["attention_backend"] = fp8_backend
            elif _flash_attn_is_selectable():
                # Also an FP8 KV cache below sm_89, which nothing FlashInfer-free reads: vLLM refuses the pin up
                # front, where no pin would let a spawned worker pick FlashInfer and return_args keep the block.
                engine_args["attention_backend"] = "FLASH_ATTN"
            # vLLM's switch for the sm90+ warmup's unguarded flashinfer.autotuner import; dropped on older vLLM.
            if "enable_flashinfer_autotune" not in engine_args and "kernel_config" not in engine_args:
                engine_args["enable_flashinfer_autotune"] = False

        # Training builds its FP8 layers from vLLM's weight tensors, so keep block FP8 off kernels that repack
        # them (FP8 Marlin on sm89, vLLM >= 0.29). Not for `vllm serve` or the async engine: nothing is shared.
        if (is_fp8 or native_fp8 is not None) and DEVICE_TYPE == "cuda" and not (return_args or use_async):
            _good_keys = inspect.signature(EngineArgs).parameters.keys()
            fp8_share_args, fp8_share_message = _vllm_fp8_block_share_backend_args(engine_args, _good_keys)
            if fp8_share_args:
                engine_args.update(fp8_share_args)
                print(fp8_share_message)

        # torchrun / DDP: one engine per rank in the job's process group (see the helper).
        # The async engine always runs its core in a subprocess, which external_launcher refuses.
        torchrun_info = None if (return_args or use_async) else _torchrun_launch_info()
        tensor_parallel_size = _check_vllm_tensor_parallel(
            tensor_parallel_size, config, use_bitsandbytes, is_fp8, fp8_mode, use_async, use_engine,
            return_args, expert_parallel, is_vision_model, torchrun_info,
        )
        if tensor_parallel_size > 1:
            engine_args["tensor_parallel_size"] = tensor_parallel_size
        vllm_local_rank = None
        if torchrun_info is not None:
            vllm_local_rank = _setup_vllm_external_launcher(engine_args, torchrun_info)
        if expert_parallel:
            engine_args.update(_vllm_expert_parallel_engine_args(
                torchrun_info, unsloth_vllm_standby, use_async or use_engine or return_args, max_loras,
            ))

        # Older vLLM has no such arg; the filter below drops unknown keys, so this is a
        # no-op there rather than a TypeError.
        good_keys = inspect.signature(AsyncEngineArgs if use_async else EngineArgs).parameters.keys()
        old_keys = list(engine_args.keys())
        for key in old_keys:
            if key not in good_keys:
                del engine_args[key]
                print(f"Unsloth: Not an error, but `{key}` is not supported in vLLM. Skipping.")
            pass
        pass
        # After the filter (no "not supported" line). Not for `vllm serve`: own process, CLI drops False.
        if not return_args:
            engine_args.update(_vllm_colocated_cache_args(good_keys, engine_args.get("enable_prefix_caching")))
        ssm_dtype_args, ssm_dtype_message = _vllm_mamba_ssm_cache_dtype_args(config, good_keys, training)
        engine_args.update(ssm_dtype_args)
        if ssm_dtype_message is not None:
            print(ssm_dtype_message)

        # Not for return_args: `vllm serve` takes no hf_overrides callable.
        if not return_args:
            engine_args.update(qwen4_moe_vllm_engine_args(config, model_name, engine_args))

        # Read back from engine_args, after the filter above, so the banner can only
        # report what vLLM was given: swap_space left EngineArgs in vLLM 0.18.0.
        swap_msg = f"Also swap space = {engine_args['swap_space']} GB." \
            if "swap_space" in engine_args else "Swap space is left to vLLM."
        print(
            f"Unsloth: vLLM loading {model_name} with actual GPU utilization = {round(actual_gpu_memory_utilization*100, 2)}%\n"\
            f"Unsloth: Your GPU has {message} with VRAM = {total_memory_gb} GB.\n"\
            f"Unsloth: Using conservativeness = {conservativeness}. Chunked prefill tokens = {engine_args.get('max_num_batched_tokens', 'vLLM default')}. Num Sequences = {engine_args.get('max_num_seqs', 'vLLM default')}.\n"\
            f"Unsloth: vLLM's KV Cache can use up to {round(memory_left_for_kv_cache_gb, 2)} GB. {swap_msg}"
        )

        # Quick exit. The finally below restores the patch on the way out.
        if return_args:
            rocm_gemm_tables.put_back()  # `vllm serve` is started next and does not import unsloth
            _warn_padded_vocab_for_serve(config)
            # No engine is built here, so nothing will ever reach delete_vllm to lift the
            # block, and the failure arm below is not reached either. Hand flashinfer back
            # rather than poisoning the session for good.
            #
            # Unless the block is still the only protection left. On an older vLLM whose
            # EngineArgs has no attention_backend, the filter above just dropped the key,
            # so unblocking would leave the caller with no exclusion at all and vLLM free
            # to pick FlashInfer again. Keep the block in that case: a hidden module is
            # the lesser harm next to the JIT failure this exists to avoid.
            if _UNSLOTH_FLASHINFER_BLOCK_OWNERS == 0 and (
                not _UNSLOTH_FLASHINFER_UNUSABLE or "attention_backend" in engine_args
            ):
                _unblock_flashinfer_import()
                _UNSLOTH_FLASHINFER_UNUSABLE = False
            return engine_args

        # Only for engines built here: return_args callers (e.g. `vllm serve`) start
        # their own process without the runner setting below.
        # Before the ReplaySSM conflict test: a user V1 runner turns routing replay off, ReplaySSM stays.
        replay_runner_action = _routing_replay_model_runner(engine_args, config)
        if replay_runner_action == "replay_off" and replay_moe_pin:
            engine_args.pop("moe_backend", None)
        if pre_speculation_sizes is not None and "speculative_config" not in engine_args:
            approx_max_num_seqs, max_num_batched_tokens, seqs, tokens = pre_speculation_sizes
            for key, value in (("max_num_seqs", seqs), ("max_num_batched_tokens", tokens)):
                if value is None:
                    engine_args.pop(key, None)
                else:
                    engine_args[key] = value
        replayssm_set_runner = False
        replayssm_mode = _vllm_replayssm_mode()
        # A runner the user forced to V2 would only get the engine refused and rebuilt.
        if replayssm_mode == "auto" and os.environ.get("VLLM_USE_V2_MODEL_RUNNER", "").strip().lower() in ("1", "true"):
            replayssm_mode = "off"
        replayssm_type = getattr(getattr(config, "text_config", None) or config, "model_type", None)
        # Opt-in: vLLM 0.31 runs ReplaySSM on Model Runner V1 only, which costs Qwen3.5 more than the ring saves.
        if replayssm_mode == "auto" and replayssm_type in _REPLAYSSM_GDN_MODEL_TYPES:
            replayssm_mode = "off"
        if replayssm_mode != "off":
            replayssm_skip = _vllm_replayssm_skip_reason(config, good_keys, DEVICE_TYPE)
            if replayssm_skip is None and engine_args.get("enable_return_routed_experts"):
                # vLLM 0.31 refuses capture on V1, which ReplaySSM pins: routing replay wins.
                from .routing_replay import _vllm_at_least
                if _vllm_at_least(0, 31):
                    replayssm_skip = "routing replay needs Model Runner V2 on this vLLM, ReplaySSM needs V1"
            if replayssm_skip is None and not (
                _patch_vllm_replayssm_mamba2(replayssm_type) if replayssm_type in _REPLAYSSM_MAMBA2_MODELS
                else _patch_vllm_replayssm_gdn() if replayssm_type in _REPLAYSSM_GDN_MODEL_TYPES
                else True
            ):
                replayssm_skip = f"this vLLM cannot enable ReplaySSM for {replayssm_type!r}"
            if replayssm_skip is None:
                engine_args["use_replayssm"] = True
                print(
                    "Unsloth: vLLM ReplaySSM decode is on for faster SSM / linear attention rollouts. "
                    "Set UNSLOTH_VLLM_REPLAYSSM=0 to turn it off."
                )
                # vLLM 0.31's Triton ReplaySSM path only runs on Model Runner V1, no longer
                # the CUDA default. Left set: vLLM caches env reads once the engine is up.
                if "VLLM_USE_V2_MODEL_RUNNER" not in os.environ:
                    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
                    replayssm_set_runner = True
                    _UNSLOTH_SET_V1_RUNNER = True
            elif replayssm_mode == "on":
                print(f"Unsloth: UNSLOTH_VLLM_REPLAYSSM=1 ignored: {replayssm_skip}.")
        pass

        # Keep trying until success (2 times)
        trials = 0
        race_trials = 0
        # torchrun: a retry decision taken after vLLM's cross-rank memory check must be the same on every rank.
        count_reduces = torchrun_info is not None and _count_external_launcher_memory_reduces()
        while True:
            registries_before = _snapshot_dynamo_engine_registries()
            reduces_before = _EXTERNAL_LAUNCHER_MEMORY_REDUCES
            loaded = False
            try:
                with inkling2_profile_split_scope(config), rocm_gemm_tables.for_children():
                    if use_async:
                        llm = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**engine_args))
                    else:
                        # external_launcher reads LOCAL_RANK as the device index: remap it only
                        # while the engine starts when the launcher masked one card per rank.
                        scoped = {} if vllm_local_rank is None else {"LOCAL_RANK": str(vllm_local_rank)}
                        with _scoped_environ(scoped):
                            if use_engine:
                                llm = LLMEngine.from_engine_args(EngineArgs(**engine_args))
                            else:
                                llm = LLM(**engine_args)
                pass
                loaded = True
                break
            except Exception as error:
                # A terminal raise chains this traceback as __context__: free the engine's frames.
                traceback.clear_frames(error.__traceback__)
                error = str(error)
                agree = count_reduces and _EXTERNAL_LAUNCHER_MEMORY_REDUCES > reduces_before
                if agree:
                    _external_launcher_attempt_agreed(failed = True, error = error)
                # Every rank failed past vLLM's memory MIN, but each picks retry or raise on its own error
                # and budget: retry only if every rank does, else a lone retry waits in that MIN.
                retrying = True
                try:
                    # `expandable_segments:True` + sleep/standby mode is a deterministic
                    # config clash raised by CuMemAllocator.__init__, not an OOM, and
                    # retrying with a smaller gpu_memory_utilization can never clear it.
                    # Its text mentions PYTORCH_CUDA_ALLOC_CONF (ours) or "memory pool"
                    # (upstream vLLM), so a loose "alloc" / "memory" substring test
                    # reported it as an OOM and sent users to fixes that cannot work.
                    if _is_expandable_segments_error(error):
                        raise RuntimeError(_expandable_segments_standby_message(error))
                    # Config validation, before any allocation: load once more without it.
                    if engine_args.get("use_replayssm") and _is_vllm_replayssm_refusal(error):
                        engine_args.pop("use_replayssm")
                        if replayssm_set_runner:
                            os.environ.pop("VLLM_USE_V2_MODEL_RUNNER", None)
                            _UNSLOTH_SET_V1_RUNNER = False
                        print(f"Unsloth: vLLM refused ReplaySSM, loading without it.\nError:\n{error}")
                        continue
                    # A transient race: retry the *identical* load rather than fall
                    # through to the generic "memory" branch below, which would shrink
                    # gpu_memory_utilization and max_num_seqs for the rest of the run
                    # over a failure neither caused. Standby is excluded because
                    # CuMemAllocator is a singleton in this process, so a second load
                    # would stack on the failed attempt's pool. Counted separately from
                    # `trials` so a race followed by a genuine OOM still gets its
                    # shrink-and-retry.
                    if _is_memory_profiling_race_error(error):
                        race_trials += 1
                        if race_trials < _MEMORY_PROFILING_RACE_MAX_TRIALS and not unsloth_vllm_standby:
                            print(
                                f"Unsloth: Another process on this GPU freed memory while vLLM was profiling. "
                                f"Retrying the load unchanged ({race_trials} of {_MEMORY_PROFILING_RACE_MAX_TRIALS}).\n"
                                f"Error:\n{error}"
                            )
                            continue
                        raise RuntimeError(_memory_profiling_race_message(
                            error,
                            trials = race_trials,
                            unsloth_vllm_standby = unsloth_vllm_standby,
                        ))
                    trials += 1
                    if trials >= 2 or unsloth_vllm_standby:
                        # Sleep mode uses CuMemAllocator which can't run multiple instances in single process.
                        # We can't do retry because vLLM will fail to load with said error.
                        if unsloth_vllm_standby and _is_out_of_memory_error(error):
                            raise MemoryError(
                                f"Unsloth: Your GPU ran out of memory loading vLLM with standby mode enabled.\n"
                                f"Your GPU has {total_gb:.1f} GB VRAM with gpu_memory_utilization={gpu_memory_utilization:.3f}.\n"
                                f"Try one of these fixes:\n"
                                f"  1. Lower gpu_memory_utilization: model, tokenizer = FastLanguageModel.from_pretrained(..., gpu_memory_utilization=0.6)\n"
                                f"  2. Disable standby mode: remove os.environ['UNSLOTH_VLLM_STANDBY'] = '1'\n"
                                f"  3. Use a smaller model or quantization (load_in_4bit=True)\n"
                                f"Original error: {error}"
                            )
                        raise RuntimeError(error)

                    if "gpu_memory_utilization" in error or "memory" in error:
                        approx_max_num_seqs, max_num_batched_tokens = _shrink_for_memory_retry(
                            approx_max_num_seqs, max_num_batched_tokens, max_seq_length,
                            engine_args.get("speculative_config") if enable_lora else None,
                        )
                        engine_args["max_num_seqs"] = approx_max_num_seqs
                        engine_args["max_num_batched_tokens"] = max_num_batched_tokens
                        engine_args["gpu_memory_utilization"] *= 0.85
                        print(
                            f"Unsloth: Retrying vLLM to process {approx_max_num_seqs} sequences and {max_num_batched_tokens} tokens in tandem.\n"\
                            f"Error:\n{error}"
                        )
                    else:
                        # Detect FlashInfer JIT compilation failures due to missing nvcc/ninja
                        error_lower = error.lower()
                        if ("could not find nvcc" in error_lower) or \
                           ("cuda_home" in error_lower and "does not exist" in error_lower):
                            raise RuntimeError(
                                f"FlashInfer failed to JIT-compile: nvcc (CUDA compiler) not found.\n"
                                f"Fix options:\n"
                                f"  1. Install the CUDA toolkit (nvcc) or set CUDA_HOME to your CUDA installation\n"
                                f"  2. Disable FlashInfer: set environment variable UNSLOTH_VLLM_NO_FLASHINFER=1\n"
                                f"     e.g. import os; os.environ['UNSLOTH_VLLM_NO_FLASHINFER'] = '1'  # before importing unsloth\n"
                                f"Original error: {error}"
                            )
                        elif ("ninja" in error_lower) and \
                             ("no such file" in error_lower or "errno 2" in error_lower or "not found" in error_lower):
                            raise RuntimeError(
                                f"FlashInfer failed to JIT-compile: ninja (build tool) not found.\n"
                                f"Fix options:\n"
                                f"  1. Install ninja: pip install ninja\n"
                                f"  2. Disable FlashInfer: set environment variable UNSLOTH_VLLM_NO_FLASHINFER=1\n"
                                f"     e.g. import os; os.environ['UNSLOTH_VLLM_NO_FLASHINFER'] = '1'  # before importing unsloth\n"
                                f"Original error: {error}"
                            )
                        raise RuntimeError(error)
                except BaseException:
                    retrying = False
                    raise
                finally:
                    if agree:
                        _external_launcher_retry_agreed(retrying, error)
                        # Ranks of one TP engine can take different retry branches (race vs shrink): rejoin on one tuple.
                        if retrying and "max_num_seqs" in engine_args and int(tensor_parallel_size or 1) > 1:
                            approx_max_num_seqs, max_num_batched_tokens = _vllm_tp_engine_min(
                                torchrun_info, tensor_parallel_size, (approx_max_num_seqs, max_num_batched_tokens),
                            )
                            engine_args["max_num_seqs"] = approx_max_num_seqs
                            engine_args["max_num_batched_tokens"] = max_num_batched_tokens
            finally:
                # Every failed exit drops the engine's registry roots; its frames were cleared above.
                if not loaded: _release_failed_vllm_engine(registries_before)
            pass
        pass
        _UNSLOTH_KEEP_NVFP4_CT_WEIGHTS = _UNSLOTH_NVFP4_DROP_INPUT_SCALES = False
        if count_reduces and _EXTERNAL_LAUNCHER_MEMORY_REDUCES > reduces_before:
            _external_launcher_attempt_agreed(failed = False)
        # Save maximum requests length since llm.generate fails to partition inputs sometimes
        llm.approx_max_num_seqs = approx_max_num_seqs
        _install_single_bos_generate(llm)
        if engine_args.get("enable_return_routed_experts", False):
            from .routing_replay import wrap_vllm_generate
            wrap_vllm_generate(llm)
        if _score_centering_k() > 0:
            from .score_centering import wrap_vllm_generate_topk
            wrap_vllm_generate_topk(llm, _score_centering_k())
        _suppress_vllm_unsampleable_ids(
            llm, config, speculative = engine_args.get("speculative_config", None) is not None,
        )
        if expert_parallel:
            llm._unsloth_expert_parallel = int(engine_args["data_parallel_size"])
            _keep_loras_in_ep_dummy_batches(llm)
        if tensor_parallel_size > 1:
            llm._unsloth_tensor_parallel = tensor_parallel_size
            _install_tp_group_generate(llm)
            if _merged_rollout_enabled() and not _merged_rollout_automatic():
                _merged_rollout_log_once(
                    "Unsloth: merged-weight vLLM rollouts are off for a tensor parallel engine (the fold needs "
                    "whole weights); vLLM LoRA serves the adapters instead."
                )
        if not expert_parallel and tensor_parallel_size == 1 and _merged_rollout_enabled() and _merged_rollout_auto_engine_ok(
            enable_lora, use_async, use_engine, use_bitsandbytes, is_fp8, engine_args, is_vision_model,
        ):
            llm._unsloth_lora_without_attention = "lora_target_modules" in engine_args
            install_merged_rollout_engine_wrapper(llm)
        if _UNSLOTH_FLASHINFER_UNUSABLE:
            # This engine now depends on the block for its lazy run time imports.
            _UNSLOTH_FLASHINFER_BLOCK_OWNERS += 1

    except BaseException:
        _UNSLOTH_KEEP_NVFP4_CT_WEIGHTS = _UNSLOTH_NVFP4_DROP_INPUT_SCALES = False
        # The block exists to protect an engine. If we never got one, there is nothing to
        # protect, and leaving flashinfer hidden would break an unrelated later import in
        # the same session for no reason. A successful load keeps the block, because vLLM
        # imports FlashInfer lazily at run time, long after the engine is built.
        #
        # Unless an earlier engine is still alive and still owns it. The block is
        # process-wide, so clearing it here would expose FlashInfer to that engine and
        # hand it the very JIT failure this avoids.
        if _UNSLOTH_FLASHINFER_BLOCK_OWNERS == 0:
            _unblock_flashinfer_import()
            _UNSLOTH_FLASHINFER_UNUSABLE = False
        raise
    finally:
        unpatch_vllm_compute_dtype(BitsAndBytesConfig)

    # Check if sleep mode, and send the model to sleep
    # This is to counteract OOMs before GRPO is launched like pre-inference runs
    # if unsloth_vllm_standby and not standby_util_override:
    #     print(f"Unsloth: Standby mode is enabled. Pre-sleeping vLLM model to reduce OOMs.")
    #     llm.sleep(os.environ.get('VLLM_SLEEP_MODE', "1"))

    # GRPO warns when an FP8 KV cache runs without the vLLM importance sampling correction.
    try:
        llm._unsloth_float8_kv_cache = bool(float8_kv_cache)
    except Exception:
        pass

    # Cleanup
    collect_garbage(after = _device_empty_cache)
    return llm
pass


def create_batches(requests, num_sequences = 64):
    # All Unsloth Zoo code licensed under LGPLv3
    # llm.generate must be batched
    num_sequences = max(int(num_sequences), 1)
    return [requests[i:i+num_sequences] for i in range(0, len(requests), num_sequences)]
pass


@torch.inference_mode
def save_lora(model, save_directory, *args, **kwargs):
    # All Unsloth Zoo code licensed under LGPLv3
    if isinstance(model, torch.nn.Module) and model.__dict__.get("_unsloth_ep", None) is not None:
        raise NotImplementedError(
            "Unsloth: save_lora would write only this rank's experts under expert parallel. "
            "Call model.save_pretrained(directory) on every rank instead."
        )
    dtype = model.get_input_embeddings().weight.dtype
    # Cast to float16 / bfloat16. Keeps modules_to_save copies, DoRA magnitudes and trainable_token_indices deltas:
    # PEFT's save_pretrained raises KeyError when a passed state_dict lacks the first two kinds.
    state_dict = {
        k: (v.to(dtype) if v.is_floating_point() else v)
        for k, v in _save_lora_state_dict(model).items()
    }
    kwargs["state_dict"] = state_dict
    rank, world_size = _distributed_rank_and_world()
    if world_size <= 1 or kwargs.get("push_to_hub", False):
        # push_to_hub names the repo after save_directory, so a push keeps the real path, on whichever rank calls it.
        model.save_pretrained(save_directory = save_directory, *args, **kwargs)
        return
    # DDP: each rank writes its own copy and swaps it in atomically; rank 0 alone would leave others reading a missing
    # or half-written folder, and a barrier would deadlock a rank-0-gated save.
    kwargs["push_to_hub"] = False
    _save_dir_atomically(
        lambda tmp: model.save_pretrained(save_directory = tmp, *args, **kwargs),
        save_directory, rank,
    )
pass


def _distributed_rank_and_world():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
    except Exception:
        pass
    return 0, 1
pass


def _save_dir_atomically(save_fn, save_directory, rank):
    """save_fn(tmp_dir) into a private folder, then os.replace each file into save_directory.

    os.replace is atomic on one filesystem, so a rank reading the folder sees a whole old or a
    whole new file, never one another rank is still writing (all ranks write the same bytes).
    """
    # All Unsloth Zoo code licensed under LGPLv3
    save_directory = os.fspath(save_directory)
    import tempfile
    parent, base = os.path.split(save_directory.rstrip(os.sep) or save_directory)
    parent = parent or os.curdir
    os.makedirs(parent, exist_ok = True)
    # mkdtemp: owner-only, unpredictable O_EXCL name a peer writing the parent cannot pre-create or link.
    tmp = tempfile.mkdtemp(prefix = f"{base}.unsloth_tmp_rank{rank}_", dir = parent)
    try:
        save_fn(tmp)
        for root, _, files in os.walk(tmp):
            rel = os.path.relpath(root, tmp)
            target = save_directory if rel == "." else os.path.join(save_directory, rel)
            os.makedirs(target, exist_ok = True)
            for name in files:
                # A re-save keeps the mode of the file it replaces (weights the user restricted stay restricted).
                keep_mode(os.path.join(root, name), os.path.join(target, name))
                os.replace(os.path.join(root, name), os.path.join(target, name))
    finally:
        shutil.rmtree(tmp, ignore_errors = True)
pass


# Uncached: a directory can be re-saved with another r / lora_alpha mid-process (#2097).
def get_peft_config(save_directory):
    with open(os.path.join(save_directory, "adapter_config.json"), encoding = "utf-8") as f:
        config = json.load(f)
    return config
pass


def _lora_adapter_name(model):
    """The adapter load_lora serves: the active one, which PEFT names "default" unless the caller renamed it."""
    # All Unsloth Zoo code licensed under LGPLv3
    configs = getattr(model, "peft_config", None) or {}
    name = getattr(model, "active_adapter", None)
    if isinstance(name, (list, tuple)):
        name = name[0] if len(name) == 1 else None
    if isinstance(name, str) and name in configs: return name
    if "default" not in configs and len(configs) == 1: return next(iter(configs))
    return "default"
pass


_LORA_KEY_RE = re.compile(r"\.lora_(?:embedding_)?[AB](?:\.|$)")
_SAVE_LORA_KEY_RE = re.compile(
    r"\.(?:lora_(?:embedding_)?[AB]|lora_magnitude_vector|modules_to_save|trainable_tokens_delta)(?:\.|$)"
)
_VLLM_SUPPORTED_MODULES_TO_SAVE = frozenset(("classifier", "score"))


def _strip_lora_adapter_name(state_dict, name):
    """vLLM reads lora_A.weight / lora_embedding_A, PEFT names it lora_A.<adapter>.weight / lora_embedding_A.<adapter>;
    other adapters' tensors stay out. Same anchored rule for "default": a blind replace kept e.g. DPO's "ref"
    adapter and renamed module names such as "default_mlp"."""
    # All Unsloth Zoo code licensed under LGPLv3
    segment = re.compile(r"\.lora_((?:embedding_)?[AB])\." + re.escape(name) + r"(?=\.|$)")
    return {segment.sub(r".lora_\1", k):v for k, v in state_dict.items() if segment.search(k)}
pass


_LIVE_LORA_CONFIGS = {}
def _live_lora_config(model, save_directory):
    """Live config, written once per process: a stale adapter_config.json means wrong r / lora_alpha (#2097)."""
    # All Unsloth Zoo code licensed under LGPLv3
    config = model.peft_config[_lora_adapter_name(model)]
    # Raw path key: os.path.abspath would cost a getcwd syscall per GRPO step.
    cached = _LIVE_LORA_CONFIGS.get(save_directory)
    if cached is None or cached[0] is not config:
        rank, world_size = _distributed_rank_and_world()
        if world_size <= 1:
            config.save_pretrained(save_directory)
        else:
            # Every DDP rank writes this file and another rank's vLLM may be reading it.
            _save_dir_atomically(config.save_pretrained, save_directory, rank)
        cached = (config, get_peft_config(save_directory))
        _LIVE_LORA_CONFIGS[save_directory] = cached
    return cached[1]
pass


def _check_lora_rank_fits(model, save_directory):
    """vLLM raises this inside its step and keeps the request scheduled, failing every later generate."""
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        # Only r, as vLLM's validate_legal: a rank_pattern entry may match no saved tensor.
        r = get_peft_config(save_directory).get("r", None)
        engine = model.vllm_engine.llm_engine
        lora_config = getattr(getattr(engine, "vllm_config", None), "lora_config", None) \
            or getattr(engine, "lora_config", None)
        max_lora_rank = lora_config.max_lora_rank
    except Exception:
        return
    if isinstance(r, int) and isinstance(max_lora_rank, int) and r > max_lora_rank:
        raise ValueError(
            f"Unsloth: The LoRA adapter in {save_directory} has r = {r} (its adapter_config.json), "
            f"but vLLM was started with max_lora_rank = {max_lora_rank}.\n"
            "That folder may be from an earlier run with a larger rank: re-save it with "
            f"model.save_lora, or load the model with max_lora_rank >= {r}."
        )
pass


def vllm_lora_already_loaded(model):
    # All Unsloth Zoo code licensed under LGPLv3
    # Check if LoRA is loaded - if not, we should load the first one
    m = model.vllm_engine.llm_engine.model_executor.driver_worker.model_runner
    lora_cache = m.lora_manager._adapter_manager._active_adapters.cache

    layers = m.model.model.layers
    v_layer = layers[0]
    print(lora_cache, v_layer.self_attn.qkv_proj.lora_a_stacked[0].data_ptr())
    return len(lora_cache) != 0
pass


def prepare_vllm_lora_loading(model):
    # All Unsloth Zoo code licensed under LGPLv3
    # Get all vLLM LoRAs
    assert(hasattr(model, "vllm_engine"))

    # Must split into 2 lists since B is scaled in vLLM
    model_loras_A, model_loras_B = [], []
    vllm_loras_A,  vllm_loras_B  = [], []
    vllm_model = model.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model

    for v_layer, m_layer in zip(vllm_model .model.layers, model.model.model.layers):
        model_loras_A.append(m_layer.self_attn.q_proj.lora_A.default.weight)
        model_loras_A.append(m_layer.self_attn.k_proj.lora_A.default.weight)
        model_loras_A.append(m_layer.self_attn.v_proj.lora_A.default.weight)
        vllm_loras_A .append(v_layer.self_attn.qkv_proj.lora_a_stacked[0])
        vllm_loras_A .append(v_layer.self_attn.qkv_proj.lora_a_stacked[1])
        vllm_loras_A .append(v_layer.self_attn.qkv_proj.lora_a_stacked[2])

        sq = m_layer.self_attn.q_proj.scaling["default"]
        sk = m_layer.self_attn.k_proj.scaling["default"]
        sv = m_layer.self_attn.v_proj.scaling["default"]
        sq = None if sq == 1.0 else sq
        sk = None if sk == 1.0 else sk
        sv = None if sv == 1.0 else sv
        model_loras_B.append( m_layer.self_attn.q_proj.lora_B.default.weight)
        model_loras_B.append( m_layer.self_attn.k_proj.lora_B.default.weight)
        model_loras_B.append( m_layer.self_attn.v_proj.lora_B.default.weight)
        vllm_loras_B .append((v_layer.self_attn.qkv_proj.lora_b_stacked[0], sq,))
        vllm_loras_B .append((v_layer.self_attn.qkv_proj.lora_b_stacked[1], sk,))
        vllm_loras_B .append((v_layer.self_attn.qkv_proj.lora_b_stacked[2], sv,))

        so = m_layer.self_attn.o_proj.scaling["default"]
        so = None if so == 1.0 else so
        model_loras_A.append(m_layer.self_attn.o_proj.lora_A.default.weight)
        vllm_loras_A .append(v_layer.self_attn.o_proj.lora_a_stacked[0])
        model_loras_B.append( m_layer.self_attn.o_proj.lora_B.default.weight)
        vllm_loras_B .append((v_layer.self_attn.o_proj.lora_b_stacked[0], so,))

        model_loras_A.append(m_layer.mlp.gate_proj.lora_A.default.weight)
        model_loras_A.append(m_layer.mlp.  up_proj.lora_A.default.weight)
        vllm_loras_A .append(v_layer.mlp.gate_up_proj.lora_a_stacked[0])
        vllm_loras_A .append(v_layer.mlp.gate_up_proj.lora_a_stacked[1])

        sg = m_layer.mlp.gate_proj.scaling["default"]
        su = m_layer.mlp.  up_proj.scaling["default"]
        sg = None if sg == 1.0 else sg
        su = None if su == 1.0 else su
        model_loras_B.append( m_layer.mlp.gate_proj.lora_B.default.weight)
        model_loras_B.append( m_layer.mlp.  up_proj.lora_B.default.weight)
        vllm_loras_B .append((v_layer.mlp.gate_up_proj.lora_b_stacked[0], sg,))
        vllm_loras_B .append((v_layer.mlp.gate_up_proj.lora_b_stacked[1], su,))

        sd = m_layer.mlp.down_proj.scaling["default"]
        sd = None if sd == 1.0 else sd
        model_loras_A.append(m_layer.mlp.down_proj.lora_A.default.weight)
        vllm_loras_A .append(v_layer.mlp.down_proj.lora_a_stacked[0])
        model_loras_B.append( m_layer.mlp.down_proj.lora_B.default.weight)
        vllm_loras_B .append((v_layer.mlp.down_proj.lora_b_stacked[0], sd,))
    pass

    for model_lora_A, vllm_lora_A in zip(model_loras_A, vllm_loras_A):
        assert(model_lora_A.squeeze().shape == vllm_lora_A.squeeze().shape)
    for model_lora_B, (vllm_lora_B, s,) in zip(model_loras_B, vllm_loras_B):
        assert(model_lora_B.squeeze().shape == vllm_lora_B.squeeze().shape)
    pass

    model.model_loras_A = model_loras_A
    model.model_loras_B = model_loras_B
    model. vllm_loras_A = vllm_loras_A
    model. vllm_loras_B = vllm_loras_B
    return
pass


def load_lora_directly(model):
    # All Unsloth Zoo code licensed under LGPLv3
    # Load LoRAs directly from model into vLLM internal LoRAs
    model_loras_A = model.model_loras_A
    model_loras_B = model.model_loras_B
    vllm_loras_A  = model. vllm_loras_A
    vllm_loras_B  = model. vllm_loras_B

    for model_lora_A, vllm_lora_A in zip(model_loras_A, vllm_loras_A):
        vllm_lora_A.copy_(model_lora_A, non_blocking = True)
    pass

    # Must also scale B with scaling since vLLM does this
    for model_lora_B, (vllm_lora_B, s) in zip(model_loras_B, vllm_loras_B):
        vllm_lora_B.copy_(model_lora_B, non_blocking = True)
        if s is not None: vllm_lora_B *= s
    pass
    # Must block!
    if DEVICE_TYPE == "npu": torch.npu.synchronize()
    else: torch.cuda.synchronize()
pass


from peft import PeftType

@torch.inference_mode
def convert_lora_modules(
    model,
    dtype = None,
):
    dtype = _get_dtype(dtype_from_config(model.config) if dtype is None else dtype)

    if (hasattr(model, "peft_config") and "default" in model.peft_config) \
        and (model.peft_config["default"].peft_type == PeftType.LORA):

        state_dict = model.state_dict().items()
        state_dict = {
            k : v.detach().clone() for k, v in state_dict \
            if (v.dtype != dtype) and \
               (".lora_A.default" in k or ".lora_B.default" in k)
        }
        if len(state_dict) == 0: return {}

        for name, module in model.named_modules():
            if name + ".default.weight" in state_dict:
                exec(f"module.to({dtype})")
        pass
        return state_dict
    return {}
pass


@torch.inference_mode
def return_lora_modules(
    model,
    state_dict = {},
    dtype = torch.float32,
):
    if state_dict == {} or state_dict is None: return
    dtype = _get_dtype(dtype_from_config(model.config) if dtype is None else dtype)

    if (hasattr(model, "peft_config") and "default" in model.peft_config) \
        and (model.peft_config["default"].peft_type == PeftType.LORA):

        for name, module in model.named_modules():
            old_name = name + ".default.weight"
            old_weight = state_dict.get(old_name, None)
            if old_weight is not None:
                exec(f"module.to({dtype})")
        pass
        return
    return
pass


# Whole segments: Qwen shared_expert stays servable; Gemma 4 moe remapped by saving_utils.py.
_MOE_EXPERT_LORA_SEGMENTS = ("experts", "moe")

# Names meaning expert only under their parent: GraniteMoE experts on transformers 4.57 to 5.0; the same pair is a DENSE
# nn.Linear at shared_mlp.input_linear in granitemoeshared, _swa, hybrid and granite_speech, which must stay servable.
_MOE_EXPERT_LORA_QUALIFIED_SEGMENTS = (
    ("block_sparse_moe", "input_linear"),
    ("block_sparse_moe", "output_linear"),
)


def _is_moe_expert_lora_key(key):
    """True when an adapter key sits on a stacked MoE expert tensor."""
    # All Unsloth Zoo code licensed under LGPLv3
    parts = key.split(".")
    if any(part in _MOE_EXPERT_LORA_SEGMENTS for part in parts):
        return True
    return any(
        (parent, child) in _MOE_EXPERT_LORA_QUALIFIED_SEGMENTS
        for parent, child in zip(parts, parts[1:])
    )


def _is_moe_per_expert_lora_key(key):
    """True for a per-expert 2D adapter key (`experts.<i>.gate_proj`, Mixtral `experts.<i>.w1`).

    vLLM's 2D FusedMoEWithLoRA reads this layout when the model is not `is_3d_moe_weight` (vllm/lora/utils.py).
    """
    # All Unsloth Zoo code licensed under LGPLv3
    parts = key.split(".")
    return any(
        part in _MOE_EXPERT_LORA_SEGMENTS and child.isdigit()
        for part, child in zip(parts, parts[1:])
    )


def _require_safe_adapter_bin_load(bin_path):
    # torch < 2.6 runs code from a crafted pickle even with weights_only=True.
    # All Unsloth Zoo code licensed under LGPLv3
    from packaging.version import Version
    if Version(str(torch.__version__)).release < (2, 6):
        raise ValueError(
            f"Unsloth: {bin_path} is a pickle, and torch {torch.__version__} cannot load one safely. "
            "Upgrade torch to 2.6 or newer, or save the adapter as adapter_model.safetensors."
        )


def _saved_adapter_lora_keys(save_directory):
    """Adapter key names in a saved PEFT adapter, read from the file on disk.

    `load_lora`'s default is load_tensors=False, which hands vLLM a path instead of
    tensors, so the in-memory state_dict check never sees those adapters. Read the key
    names off the checkpoint instead. safetensors exposes them from the header alone, so
    the common case costs no tensor IO. Returns [] when the adapter cannot be read, since
    an unreadable adapter is vLLM's error to raise, not ours to pre-empt.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    keys = []
    safetensors_path = os.path.join(save_directory, "adapter_model.safetensors")
    bin_path = os.path.join(save_directory, "adapter_model.bin")
    if os.path.isfile(safetensors_path):
        try:
            from safetensors import safe_open
            with safe_open(safetensors_path, framework = "pt") as f:
                keys = list(f.keys())
        except Exception:
            return []
    elif os.path.isfile(bin_path):
        _require_safe_adapter_bin_load(bin_path)
        try:
            state_dict = torch.load(bin_path, map_location = "cpu", weights_only = True)
            keys = list(state_dict.keys())
        except Exception:
            return []
    else:
        return []
    return [k for k in keys if _LORA_KEY_RE.search(k)]


def _saved_adapter_lora_tensors(save_directory):
    # All Unsloth Zoo code licensed under LGPLv3
    safetensors_path = os.path.join(save_directory, "adapter_model.safetensors")
    if os.path.isfile(safetensors_path):
        from safetensors.torch import load_file
        state_dict = load_file(safetensors_path, device = "cpu")
    else:
        bin_path = os.path.join(save_directory, "adapter_model.bin")
        _require_safe_adapter_bin_load(bin_path)
        state_dict = torch.load(bin_path, map_location = "cpu", weights_only = True)
    return state_dict


def _saved_adapter_expert_lora_keys(save_directory):
    """The subset of `_saved_adapter_lora_keys` that sits on stacked MoE expert tensors."""
    # All Unsloth Zoo code licensed under LGPLv3
    return [k for k in _saved_adapter_lora_keys(save_directory) if _is_moe_expert_lora_key(k)]


def _get_vllm_model_runner(model):
    """vLLM's model runner, or None when it cannot be reached.

    Everything below is a capability check on the engine that is about to serve the
    adapter, so a model we cannot inspect must stay conservative rather than optimistic.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    llm = getattr(model, "vllm_engine", None)
    if llm is None: return None
    try:
        engine = getattr(llm, "llm_engine", getattr(llm, "engine", llm))
        if hasattr(engine, "engine_core"):
            engine = engine.engine_core.engine_core
        return engine.model_executor.driver_worker.model_runner
    except Exception:
        return None
pass


def _get_vllm_lora_model(model, runner = None):
    """The live vLLM nn.Module, or None when it cannot be reached."""
    # All Unsloth Zoo code licensed under LGPLv3
    if runner is None: runner = _get_vllm_model_runner(model)
    vllm_model = getattr(runner, "model", None)
    # vLLM 0.11's CUDAGraphWrapper is no nn.Module (modules() / isinstance checks miss the model); unwrap it.
    inner = getattr(vllm_model, "__dict__", {}).get("runnable") if not isinstance(vllm_model, torch.nn.Module) else None
    return inner if isinstance(inner, torch.nn.Module) else vllm_model
pass


def _get_vllm_lora_manager(model, runner = None):
    """vLLM's LoRAModelManager, whose `.modules` is exactly what activate_adapter walks."""
    # All Unsloth Zoo code licensed under LGPLv3
    if runner is None: runner = _get_vllm_model_runner(model)
    try:
        manager = runner.lora_manager._adapter_manager
    except Exception:
        return None
    return manager if isinstance(getattr(manager, "modules", None), dict) else None
pass


def _vllm_mixed_moe_lora_enabled(model, runner = None, vllm_model = None):
    """True when this engine forces vLLM's universal 2D expert wrapper, or None if unknown.

    Read this off the LoRA stack, never off the model. `WorkerLoRAManager.__init__` always
    stores `vllm_config.lora_config` as `self.lora_config`, and `LoRAModelManager.__init__`
    resolves `is_moe and lora_config.enable_mixed_moe_lora_format` into
    `_enable_mixed_moe_lora_format`, which is the exact bit `_create_merged_loras_inplace`
    branches on. `vllm_model.vllm_config` is incidental by comparison: of the classes that
    set `is_3d_moe_weight = True`, `Qwen3VLMoeForConditionalGeneration` and
    `InternS1ProForConditionalGeneration` never assign it, so reading the mode there
    answered "not mixed" for them and let a stacked adapter through into the 2D wrapper.
    That path is silent: Unsloth's `LoRARequest` never sets `is_3d_lora_weight`, so vLLM
    takes `_slice_moe_lora_ep` on a 3D adapter instead of `_convert_3d_to_2d_moe_lora`.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    if runner is None: runner = _get_vllm_model_runner(model)
    resolved = getattr(_get_vllm_lora_manager(model, runner), "_enable_mixed_moe_lora_format", None)
    if isinstance(resolved, bool): return resolved
    if vllm_model is None: vllm_model = _get_vllm_lora_model(model, runner)
    lora_config = _vllm_worker_lora_config(runner, vllm_model)
    if lora_config is None: return None
    return getattr(lora_config, "enable_mixed_moe_lora_format", False) is True
pass


def _vllm_worker_lora_config(runner, vllm_model):
    """The engine's LoRAConfig: WorkerLoRAManager's copy first, the model's vllm_config second."""
    # All Unsloth Zoo code licensed under LGPLv3
    for lora_config in (
        getattr(getattr(runner, "lora_manager", None), "lora_config", None),
        getattr(getattr(vllm_model, "vllm_config", None), "lora_config", None),
    ):
        if lora_config is not None: return lora_config
    return None
pass


def _vllm_lora_target_names(vllm_model, manager = None, lora_config = None):
    """(full module names, bare embedding names) vLLM can bind a LoRA to, or None.

    vLLM's own `check_unexpected_modules` compares the LAST path component only
    (vllm-project/vllm#34186), which is why an adapter whose parent path is wrong passes
    it and is then dropped at `activate_adapter`. Gemma 4 is the live example: vLLM's
    module is `...layers.N.moe.experts` while the checkpoint says `...layers.N.experts`,
    and vLLM's rename regex is `$`-anchored so it never fires on a LoRA key
    (vllm-project/vllm#41754). Both end in `experts`, so only a full-name comparison
    separates them.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    if vllm_model is None: return None
    lora_types = []
    for module_path, class_name in (
        ("vllm.lora.layers.base", "BaseLayerWithLoRA"),
        ("vllm.model_executor.layers.linear", "LinearBase"),
        ("vllm.model_executor.layers.fused_moe", "MoERunner"),
    ):
        try:
            lora_types.append(getattr(__import__(module_path, fromlist = [class_name]), class_name))
        except Exception:
            pass
    if len(lora_types) == 0: return None
    lora_types = tuple(lora_types)

    packed = getattr(manager, "packed_modules_mapping", None)
    if not isinstance(packed, dict):
        # Same builder the manager uses: on a 2D MoE it adds `experts -> experts.<i>.<proj>`,
        # which get_packed_modules_mapping lacks, so per-expert keys would look unmatched.
        # LoRAModelManager.__init__ passes the mixed / shared MoE flags from lora_config
        # (a 3D model in mixed mode expands too); v0.11.2's builder takes only the model.
        try:
            from vllm.lora.utils import process_packed_modules_mapping
            kwargs = {}
            if lora_config is not None:
                accepted = inspect.signature(process_packed_modules_mapping).parameters
                for kwarg, field in (
                    ("force_2d_moe", "enable_mixed_moe_lora_format"),
                    ("enable_moe_shared_loras", "enable_moe_shared_loras"),
                ):
                    if kwarg in accepted:
                        kwargs[kwarg] = getattr(lora_config, field, False) is True
            packed = process_packed_modules_mapping(vllm_model, **kwargs)
        except Exception:
            packed = None
    if not isinstance(packed, dict):
        try:
            from vllm.model_executor.utils import get_packed_modules_mapping
            packed = get_packed_modules_mapping(vllm_model)
        except Exception:
            packed = getattr(type(vllm_model), "packed_modules_mapping", None)
    if not isinstance(packed, dict): packed = {}

    embedding_names = set()
    try:
        named_modules = list(vllm_model.named_modules())
    except Exception:
        return None
    for _, module in named_modules:
        embedding_modules = getattr(module, "embedding_modules", None)
        if isinstance(embedding_modules, dict):
            embedding_names.update(embedding_modules.keys())
    embedding_names -= _vllm_disabled_embedding_modules(manager)

    # Prefer manager's dict (names activate_adapter looks up): unwrapped modules are absent.
    raw_names = list(getattr(manager, "modules", {}) or {})
    if len(raw_names) == 0:
        raw_names = [name for name, module in named_modules
                     if name != "" and isinstance(module, lora_types)]

    names = set()
    for name in raw_names:
        # Once wrapped, named_modules reports `<module>.base_layer`; adapters name `<module>`.
        if name.endswith(".base_layer"): name = name[:-len(".base_layer")]
        names.add(name)
        # q_proj/k_proj/v_proj are one qkv_proj module in vLLM, so the adapter's own name
        # never appears in named_modules. Expand the packed mapping back out.
        parent, _, leaf = name.rpartition(".")
        for sub in packed.get(leaf, ()):
            # Once wrapped, vLLM's RoutedExperts names experts `experts.<i>.<proj>.base_layer`.
            if sub.endswith(".base_layer"): sub = sub[:-len(".base_layer")]
            names.add(f"{parent}.{sub}" if parent else sub)
    if len(names) == 0: return None
    return names, embedding_names
pass


def _vllm_disabled_embedding_modules(manager):
    """Embedding / lm_head names vLLM >= 0.35 leaves unwrapped unless enable_lora_embedding_modules is set."""
    # All Unsloth Zoo code licensed under LGPLv3
    disabled = getattr(manager, "disabled_embedding_modules", None)
    return set(disabled) if isinstance(disabled, (set, frozenset, list, tuple)) else set()
pass


def _resolve_lora_key_to_module(key, weights_mapper):
    """The vLLM module name an adapter key binds to, or None when vLLM cannot parse it."""
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        from vllm.lora.utils import parse_fine_tuned_lora_name
        parsed = parse_fine_tuned_lora_name(key.replace(".default", ""), weights_mapper)
    except Exception:
        return None
    module_name = parsed[0] if isinstance(parsed, tuple) else parsed
    # PEFT's target_parameters layout stores the gate_up half of an expert pair under
    # `<experts>.base_layer` and the down half under `<experts>` itself.
    if module_name.endswith(".base_layer"): module_name = module_name[:-len(".base_layer")]
    return module_name
pass


def _unmatched_lora_keys(model, keys):
    """Adapter keys that resolve to a module the live vLLM model does not have.

    None means "cannot tell" (no reachable engine, or an unrecognisable vLLM layout);
    [] means every key resolved.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    runner = _get_vllm_model_runner(model)
    vllm_model = _get_vllm_lora_model(model, runner)
    targets = _vllm_lora_target_names(
        vllm_model, _get_vllm_lora_manager(model, runner), _vllm_worker_lora_config(runner, vllm_model),
    )
    if targets is None: return None
    module_names, embedding_names = targets

    weights_mapper = getattr(vllm_model, "hf_to_vllm_mapper", None)
    if weights_mapper is not None:
        from .vllm_lora_worker_manager import _drop_stacked_weight_maps
        weights_mapper = _drop_stacked_weight_maps(weights_mapper)

    unmatched = []
    for key in keys:
        module_name = _resolve_lora_key_to_module(key, weights_mapper)
        # Unparseable is vLLM's error to raise with its own message, not ours to pre-empt.
        if module_name is None: continue
        if module_name in module_names: continue
        if module_name.rsplit(".", 1)[-1] in embedding_names: continue
        unmatched.append((key, module_name))
    return unmatched
pass


def _peft_max_rank(peft_config):
    """The largest rank the adapter uses, counting rank_pattern overrides."""
    # All Unsloth Zoo code licensed under LGPLv3
    if peft_config is None: return None
    get = peft_config.get if isinstance(peft_config, dict) else \
          (lambda k, d = None: getattr(peft_config, k, d))
    r = get("r", None)
    if not isinstance(r, int): return None
    rank_pattern = get("rank_pattern", None)
    if isinstance(rank_pattern, dict):
        r = max([r] + [v for v in rank_pattern.values() if isinstance(v, int)])
    return r
pass


def _is_bitsandbytes_quantized(model):
    """True for an Unsloth 4bit/8bit (bitsandbytes) model."""
    # All Unsloth Zoo code licensed under LGPLv3
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        return True
    quant_config = getattr(getattr(model, "config", None), "quantization_config", None)
    if quant_config is None: return False
    method = getattr(quant_config, "quant_method", None)
    if method is None and isinstance(quant_config, dict):
        method = quant_config.get("quant_method", None)
    return str(getattr(method, "value", method)).lower() == "bitsandbytes"
pass


def _moe_expert_lora_refusal_reason(model, peft_config, per_expert = False):
    """Why vLLM cannot serve a stacked (or, with per_expert, a per-expert 2D) MoE expert adapter here, or None when it can.

    vLLM picks `FusedMoE3DWithLoRA` (which consumes PEFT's target_parameters layout
    directly, so Unsloth's saved tensors need no conversion) exactly when the model class
    sets `is_3d_moe_weight` and the engine has not forced the 2D wrapper. Read that flag
    off the live class rather than comparing vLLM versions: it is the bit vLLM itself
    branches on, it tracks new architectures automatically, and it catches a caller who
    patches it off. A per-expert adapter needs the opposite: the 2D `FusedMoEWithLoRA`.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    runner = _get_vllm_model_runner(model)
    vllm_model = _get_vllm_lora_model(model, runner)
    if vllm_model is None:
        return "the vLLM model could not be inspected, so MoE LoRA support cannot be confirmed"

    is_3d = getattr(type(vllm_model), "is_3d_moe_weight", False) is True
    if per_expert:
        if is_3d and _vllm_mixed_moe_lora_enabled(model, runner, vllm_model) is not True:
            return (
                "this architecture sets is_3d_moe_weight, so vLLM wraps its experts with "
                "FusedMoE3DWithLoRA, which reads only the stacked layout, not per-expert adapters"
            )
    elif not is_3d:
        return (
            "this architecture does not set is_3d_moe_weight, so vLLM wraps its experts with "
            "the 2D FusedMoEWithLoRA and drops Unsloth's stacked adapter (vllm-project/vllm#41754)"
        )
    elif _vllm_mixed_moe_lora_enabled(model, runner, vllm_model) is True:
        return "enable_mixed_moe_lora_format forces vLLM's 2D expert wrapper, which cannot read a stacked adapter"

    if _is_bitsandbytes_quantized(model):
        return "vLLM does not support MoE LoRA on bitsandbytes weights, so load_in_4bit is out"

    r = _peft_max_rank(peft_config)
    if r is not None and r > 128:
        return f"r = {r} is above the max_lora_rank <= 128 that vLLM's fused MoE LoRA kernel asserts"

    return None
pass


def _remap_moe_expert_lora_keys(model, state_dict):
    """Rename Gemma 4 `layers.N.experts` adapter keys to vLLM's `layers.N.moe.experts` when only that exists.

    vLLM's own rename regex is `$`-anchored, so it never hits LoRA keys (vllm-project/vllm#41754).
    """
    # All Unsloth Zoo code licensed under LGPLv3
    if is_inkling2_config(getattr(model, "config", None)):
        return remap_inkling2_lora_keys(state_dict)
    if not any(_is_moe_expert_lora_key(k) for k in state_dict): return state_dict
    runner = _get_vllm_model_runner(model)
    vllm_model = _get_vllm_lora_model(model, runner)
    targets = _vllm_lora_target_names(
        vllm_model, _get_vllm_lora_manager(model, runner), _vllm_worker_lora_config(runner, vllm_model),
    )
    if targets is None: return state_dict
    module_names = targets[0]
    weights_mapper = getattr(vllm_model, "hf_to_vllm_mapper", None)
    if weights_mapper is not None:
        from .vllm_lora_worker_manager import _drop_stacked_weight_maps
        weights_mapper = _drop_stacked_weight_maps(weights_mapper)

    remapped = {}
    for key, value in state_dict.items():
        if _is_moe_expert_lora_key(key):
            module_name = _resolve_lora_key_to_module(key, weights_mapper)
            if module_name is not None and module_name not in module_names \
                and module_name.endswith(".experts") \
                and module_name[:-len(".experts")] + ".moe.experts" in module_names:
                new_key = re.sub(r"(?<!\.moe)\.experts\.", ".moe.experts.", key, count = 1)
                if _resolve_lora_key_to_module(new_key, weights_mapper) in module_names:
                    key = new_key
        remapped[key] = value
    return remapped
pass


_MOE_STACKED_LORA_KEY = re.compile(r"^(.*)\.(lora_A|lora_B)\.weight$")


def _moe_lone_expert_lora_prefixes(keys):
    """Expert prefixes with only one of gate_up (`.base_layer.lora_*`) / down_proj (`.lora_*`); vLLM needs both."""
    # All Unsloth Zoo code licensed under LGPLv3
    outer, base = set(), set()
    for key in keys:
        if "experts" not in key and "moe" not in key: continue
        # Per-expert 2D keys (`experts.<i>.<proj>`) are separate modules, not a stacked half.
        if not _is_moe_expert_lora_key(key) or _is_moe_per_expert_lora_key(key): continue
        match = _MOE_STACKED_LORA_KEY.match(key)
        if match is None: continue
        prefix = match.group(1)
        if prefix.endswith(".base_layer"): base.add(prefix[:-len(".base_layer")])
        else: outer.add(prefix)
    return sorted(outer - base)
pass


def _pad_lone_moe_expert_lora(model, state_dict):
    """Add a zero A/B for the missing expert half; which half is present comes from shapes vs FusedMoE3DWithLoRA buffers."""
    # All Unsloth Zoo code licensed under LGPLv3
    lone = _moe_lone_expert_lora_prefixes(state_dict)
    if len(lone) == 0: return state_dict
    runner = _get_vllm_model_runner(model)
    manager = _get_vllm_lora_manager(model, runner)
    modules = getattr(manager, "modules", None)
    if not isinstance(modules, dict): return state_dict
    vllm_model = _get_vllm_lora_model(model, runner)
    weights_mapper = getattr(vllm_model, "hf_to_vllm_mapper", None)
    if weights_mapper is not None:
        from .vllm_lora_worker_manager import _drop_stacked_weight_maps
        weights_mapper = _drop_stacked_weight_maps(weights_mapper)

    padded = dict(state_dict)
    for prefix in lone:
        A = state_dict.get(f"{prefix}.lora_A.weight")
        B = state_dict.get(f"{prefix}.lora_B.weight")
        if not torch.is_tensor(A) or not torch.is_tensor(B) or A.dim() != 2 or B.dim() != 2: continue
        module = modules.get(_resolve_lora_key_to_module(f"{prefix}.lora_A.weight", weights_mapper))
        try:
            hidden = module.w13_lora_a_stacked[0].shape[-1]
            gate_up_out = module.w13_lora_b_stacked[0].shape[-2]
            intermediate = module.w2_lora_a_stacked[0].shape[-1]
        except Exception:
            continue
        if len(module.w13_lora_b_stacked) != 1: continue  # 2D wrapper, not the stacked layout
        rank_experts = A.shape[0]
        zeros = lambda *shape: torch.zeros(shape, dtype = A.dtype, device = A.device)
        if A.shape[1] == hidden and B.shape[0] == gate_up_out:
            padded[f"{prefix}.base_layer.lora_A.weight"] = A
            padded[f"{prefix}.base_layer.lora_B.weight"] = B
            padded[f"{prefix}.lora_A.weight"] = zeros(rank_experts, intermediate)
            padded[f"{prefix}.lora_B.weight"] = zeros(hidden, rank_experts)
        elif A.shape[1] == intermediate and B.shape[0] == hidden:
            padded[f"{prefix}.base_layer.lora_A.weight"] = zeros(rank_experts, hidden)
            padded[f"{prefix}.base_layer.lora_B.weight"] = zeros(gate_up_out, rank_experts)
    return padded
pass


_MLA_KV_B_LORA_KEY = re.compile(r"(?:^|\.)kv_b_proj\.(?:base_layer\.)?lora_[AB]\.")
_MLA_PROJ_LORA_KEY = re.compile(
    r"(?:^|\.)self_attn\.(q_a_proj|kv_a_proj_with_mqa|q_b_proj|q_proj|o_proj)\.(?:base_layer\.)?lora_[AB]\."
)
# HF projection -> the vLLM module that holds it (vLLM fuses q_a_proj + kv_a_proj_with_mqa when q_lora_rank is set)
_MLA_VLLM_PROJ = {"q_a_proj": "fused_qkv_a_proj", "kv_a_proj_with_mqa": "fused_qkv_a_proj"}


def _is_vllm_lora_wrapped(module):
    return module is not None and (hasattr(module, "base_layer") or type(module).__name__.endswith("WithLoRA"))
pass


def _vllm_mla_unread_lora_projections(vllm_model):
    """MLA projections whose LoRA wrapper the forward never calls. The forward calls attn.mla_attn.X; vLLM 0.11.2
    wraps attn.X and attn.mla_attn.X separately and loads the adapter into attn.X's (0.34 shares one wrapper)."""
    # All Unsloth Zoo code licensed under LGPLv3
    unread = set()
    if not isinstance(vllm_model, torch.nn.Module): return unread
    for module in vllm_model.modules():
        mla = getattr(module, "mla_attn", None)
        if mla is None or not hasattr(module, "kv_b_proj"): continue
        for proj in ("fused_qkv_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "q_proj", "o_proj"):
            outer, inner = getattr(module, proj, None), getattr(mla, proj, None)
            if inner is None or inner is outer: continue
            if _is_vllm_lora_wrapped(outer):
                unread.add(proj)
    return unread
pass


_WARNED_TRAINABLE_TOKENS = False

def _check_lora_is_servable(model, keys, source, peft_config):
    """Refuse an adapter vLLM would accept and then silently ignore.

    Two checks, in order of how specific their message can be. First: stacked MoE expert
    keys, which vLLM serves correctly only through `FusedMoE3DWithLoRA`. Second, and the
    one that generalises: every key must resolve to a module the live engine actually
    wrapped. `load_lora`'s lora_tensors path reaches vLLM through `from_lora_tensors`,
    which unlike `from_local_checkpoint` runs no `check_unexpected_modules`, and
    `activate_adapter` then zeroes unmatched modules at debug level. So without this an
    adapter can be handed over, accepted, and dropped in silence, and GRPO keeps sampling
    rollouts from the base weights while the trainer updates the adapter.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    if keys and is_deepseek_v41_config(getattr(model, "config", None)):
        verdict = getattr(model, "_unsloth_merged_rollout_state", None)
        raise NotImplementedError(
            "Unsloth: fast_inference=True serves a DeepSeek-V4.1 LoRA only through the merged-weight rollout, "
            "which folds the adapter into the weights vLLM shares with training. vLLM's own LoRA cannot take "
            "this adapter (vLLM names the layers wq_a / wkv / wo_a / ffn.experts, the training model "
            "q_a_proj / kv_proj / o_a_proj / mlp.experts), and the fold is not used here because "
            f"{getattr(verdict, 'reason', None) or 'UNSLOTH_VLLM_MERGED_ROLLOUT is off'}.\n"
            "Unset UNSLOTH_VLLM_MERGED_ROLLOUT (or set it to 1) with a 16-bit model and plain LoRA, "
            "or use fast_inference=False."
        )
    expert_keys = [k for k in keys if _is_moe_expert_lora_key(k)]
    # Per-expert 2D and stacked keys need opposite vLLM wrappers.
    per_expert_keys = [k for k in expert_keys if _is_moe_per_expert_lora_key(k)]
    stacked_keys = [k for k in expert_keys if not _is_moe_per_expert_lora_key(k)]
    for per_expert, expert_keys in ((False, stacked_keys), (True, per_expert_keys)):
        if len(expert_keys) == 0: continue
        reason = _moe_expert_lora_refusal_reason(model, peft_config, per_expert = per_expert)
        if reason is not None:
            raise NotImplementedError(
                "Unsloth: fast_inference=True cannot serve this LoRA on MoE expert weights "
                f"({len(expert_keys)} adapter tensors in {source}, e.g. "
                f"'{sorted(expert_keys)[0]}') because {reason}.\n"
                "vLLM would generate from the base experts while training updates the "
                "adapters, so rollouts would not match the policy.\n"
                "Use fast_inference=False, or target only the attention and dense MLP projections."
            )
    pass

    if os.environ.get("UNSLOTH_DISABLE_LORA_NAME_CHECK", "0") == "1": return
    mla_keys = [k for k in keys if _MLA_KV_B_LORA_KEY.search(k)]
    if mla_keys and _vllm_mla_layers(_get_vllm_lora_model(model)):
        raise NotImplementedError(
            f"Unsloth: fast_inference=True cannot serve a LoRA on the MLA kv_b_proj ({len(mla_keys)} adapter "
            f"tensors in {source}, e.g. '{sorted(mla_keys)[0]}'). vLLM's multi-head latent attention computes "
            "through W_UK_T / W_UV derived from the base kv_b_proj weight and never applies a kv_b_proj LoRA, so "
            "rollouts would sample the base model while training updates the adapter.\n"
            "Remove kv_b_proj from target_modules, load the model in 16-bit so the merged-weight rollout folds "
            "it into the shared weights (UNSLOTH_VLLM_MERGED_ROLLOUT unset or 1), or use fast_inference=False.\n"
            "Set UNSLOTH_DISABLE_LORA_NAME_CHECK=1 to load anyway."
        )
    mla_proj_keys = [k for k in keys if _MLA_PROJ_LORA_KEY.search(k)]
    unread = _vllm_mla_unread_lora_projections(_get_vllm_lora_model(model)) if mla_proj_keys else set()
    def _unread(key):
        # kv_a_proj_with_mqa is its own module when q_lora_rank is None, else inside fused_qkv_a_proj
        proj = _MLA_PROJ_LORA_KEY.search(key).group(1)
        return proj in unread or _MLA_VLLM_PROJ.get(proj) in unread
    unread_keys = [k for k in mla_proj_keys if _unread(k)]
    if unread_keys:
        raise NotImplementedError(
            f"Unsloth: fast_inference=True cannot serve a LoRA on the MLA attention projections {sorted(unread)} with "
            f"this vLLM ({len(unread_keys)} adapter tensors in {source}, e.g. '{sorted(unread_keys)[0]}'). Its "
            "multi-head latent attention calls its own unwrapped copy of these projections, so vLLM would load "
            "the adapter and sample from the base model while training updates it.\n"
            "Upgrade vLLM, load the model in 16-bit so the merged-weight rollout folds the adapter into the "
            "shared weights (UNSLOTH_VLLM_MERGED_ROLLOUT unset or 1; not with MoE expert LoRA), or use "
            "fast_inference=False.\nSet UNSLOTH_DISABLE_LORA_NAME_CHECK=1 to load anyway."
        )
    disabled = _vllm_disabled_embedding_modules(_get_vllm_lora_manager(model, None))
    embedding_keys = [k for k in keys if _LORA_KEY_RE.split(k)[0].rsplit(".", 1)[-1] in disabled]
    if embedding_keys:
        raise NotImplementedError(
            f"Unsloth: fast_inference=True cannot serve this LoRA on the embeddings ({len(embedding_keys)} adapter "
            f"tensors in {source}, e.g. '{sorted(embedding_keys)[0]}'). This vLLM skips LoRA on embedding modules "
            "unless the engine was started with enable_lora_embedding_modules=True, so rollouts would sample the "
            "base embeddings while training updates the adapter.\n"
            "Drop the embedding modules from target_modules, or use fast_inference=False.\n"
            "Set UNSLOTH_DISABLE_LORA_NAME_CHECK=1 to load anyway."
        )
    if peft_config is not None:
        cfg_get = peft_config.get if isinstance(peft_config, dict) else (lambda k, d = None: getattr(peft_config, k, d))
        trainable_tokens = cfg_get("trainable_token_indices", None)
        global _WARNED_TRAINABLE_TOKENS
        if trainable_tokens and not _WARNED_TRAINABLE_TOKENS:
            # Warn, not refuse: such runs train today, and only the rollouts miss the trained rows.
            _WARNED_TRAINABLE_TOKENS = True
            logger.warning(
                f"Unsloth: fast_inference=True does not serve trainable_token_indices ({trainable_tokens}) in {source}. "
                "vLLM ignores PEFT's trainable_tokens_delta, so rollouts use the original embeddings for those "
                "tokens while training updates them. save_lora still saves the trained rows.\n"
                "Use fast_inference=False if the rollouts must see the trained token rows."
            )
        modules_to_save = cfg_get("modules_to_save", None) or ()
        unsupported_mts = [m for m in modules_to_save if m not in _VLLM_SUPPORTED_MODULES_TO_SAVE]
        if unsupported_mts:
            raise NotImplementedError(
                f"Unsloth: fast_inference=True cannot serve modules_to_save={unsupported_mts} in {source}. "
                "vLLM only supports modules_to_save for classification heads ('classifier', 'score'), not full-module "
                "copies such as embed_tokens, lm_head, or norms.\n"
                "Drop modules_to_save or use fast_inference=False.\nSet UNSLOTH_DISABLE_LORA_NAME_CHECK=1 to load anyway."
            )
        bias = cfg_get("bias", "none") or "none"
        for rejected, setting, fix in (
            (cfg_get("use_dora", False), "use_dora=True (DoRA)", "use_dora=False"),
            (cfg_get("lora_bias", False), "lora_bias=True", "lora_bias=False"),
            (bias != "none", f"bias={bias!r}", "bias='none'"),
        ):
            if rejected:
                raise NotImplementedError(
                    f"Unsloth: fast_inference=True cannot serve a LoRA adapter with {setting} in {source}; vLLM "
                    f"rejects it.\nSet {fix} or use fast_inference=False.\n"
                    "Set UNSLOTH_DISABLE_LORA_NAME_CHECK=1 to load anyway."
                )
    unmatched = _unmatched_lora_keys(model, keys)
    if not unmatched: return
    examples = "\n".join(f"  {k}  ->  {n}" for k, n in sorted(unmatched)[:5])
    raise RuntimeError(
        f"Unsloth: {len(unmatched)} of {len(keys)} LoRA tensors in {source} name modules "
        "that this vLLM engine does not have, so vLLM would load the adapter and then "
        f"silently ignore those tensors:\n{examples}\n"
        "This is usually a checkpoint-name against vLLM-module-name mismatch for the "
        "architecture (see vllm-project/vllm#34186 and #41754), not a problem with "
        "training. Use fast_inference=False, or target modules vLLM serves.\n"
        + (
            "UNSLOTH_VLLM_MERGED_ROLLOUT=attention builds vLLM with LoRA only on non-attention modules, "
            "so attention LoRA must be foldable (16-bit, plain LoRA); set it to 1 or unset it.\n"
            if _merged_rollout_mode() == "attention" else ""
        )
        + "Set UNSLOTH_DISABLE_LORA_NAME_CHECK=1 to load anyway."
    )
pass


# Merged-weight rollouts (UNSLOTH_VLLM_MERGED_ROLLOUT=1) fold s * B @ A into vLLM's shared weights, then copy back a
# pristine P; never W += sBA; W -= sBA, which drifts in bf16.

_MERGED_ROLLOUT_ADAPTER = "default"
_MERGED_ROLLOUT_LOGGED = set()
_MERGED_ROLLOUT_NON_LANGUAGE = re.compile(
    r"(?:^|\.)(?:vision_tower|vision_model|visual|vision|multi_modal_projector|mm_projector|"
    r"embed_vision|audio_tower|audio_model|audio|embed_audio|speech_encoder)(?:\.|$)"
)
_MERGED_ROLLOUT_EMBEDDING_LEAVES = frozenset((
    "embed_tokens", "lm_head", "wte", "wpe", "embed_in", "embed_out", "word_embeddings", "output",
))
_MERGED_ROLLOUT_ATTENTION = re.compile(r"(?:^|\.)(?:self_attn|attn|attention|self_attention)(?:\.|$)")
# Suffixes left on LoRA in attention mode; extras are harmless, a missing one fails loudly.
_MERGED_ROLLOUT_PUNICA_MODULES = (
    "gate_up_proj", "gate_proj", "up_proj", "down_proj", "experts",
    "w1", "w2", "w3", "w13", "fc1", "fc2", "c_fc", "dense_h_to_4h", "dense_4h_to_h",
    "in_proj", "out_proj", "in_proj_qkvz", "in_proj_ba", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
)
# Covers every wrapped engine call, so no call (merged or not) can see folded weights.
_MERGED_ROLLOUT_LOCK = threading.RLock()


# Counts for tests and benchmarks: outermost folds, and calls that fell back to vLLM LoRA.
_MERGED_ROLLOUT_STATS = {"folds": 0, "fallbacks": 0}


def _merged_rollout_automatic():
    """True when UNSLOTH_VLLM_MERGED_ROLLOUT is unset (or "auto"): the measured default decides.
    "0" (or any other value) is off, "1" forces every eligible layer, "attention" folds attention only."""
    # All Unsloth Zoo code licensed under LGPLv3
    return os.environ.get("UNSLOTH_VLLM_MERGED_ROLLOUT", "").strip().lower() in ("", "auto")
pass


@functools.lru_cache(maxsize = 1)
def _merged_rollout_auto_platform():
    """None when the automatic default may fold on this machine, else why not. Measured only on
    NVIDIA CUDA under Linux with the exact Triton fold (merged_rollout_exact) and vLLM >= 0.11.2;
    ROCm, XPU, Windows / WSL and older vLLM keep vLLM LoRA unless UNSLOTH_VLLM_MERGED_ROLLOUT=1."""
    # All Unsloth Zoo code licensed under LGPLv3
    if not sys.platform.startswith("linux"): return f"the platform is {sys.platform}"
    try:
        if "microsoft" in os.uname().release.lower(): return "this is WSL"
    except Exception:
        pass
    if getattr(torch.version, "hip", None) is not None: return "this is ROCm"
    if not torch.cuda.is_available(): return "CUDA is not available"
    try:
        from .merged_rollout_exact import triton as _triton
    except Exception:
        _triton = None
    if _triton is None: return "Triton is not available for the exact fold"
    try:
        if Version(vllm_version) < Version("0.11.2"): return f"vLLM {vllm_version} is older than 0.11.2"
    except Exception:
        return "the vLLM version is unknown"
    return None
pass


def _merged_rollout_mode():
    """"all": fold every LoRA layer (=1, or the automatic default where it applies). "attention": fold
    attention only, the rest stays on vLLM LoRA. None: off (=0, or the automatic default does not apply)."""
    # All Unsloth Zoo code licensed under LGPLv3
    value = os.environ.get("UNSLOTH_VLLM_MERGED_ROLLOUT", "").strip().lower()
    if value == "1": return "all"
    if value in ("attention", "attn"): return "attention"
    if value in ("", "auto"): return "all" if _merged_rollout_auto_platform() is None else None
    return None
pass


def _merged_rollout_enabled():
    # All Unsloth Zoo code licensed under LGPLv3
    return _merged_rollout_mode() is not None
pass


def _merged_rollout_auto_engine_ok(enable_lora, use_async, use_engine, use_bitsandbytes, is_fp8, engine_args,
                                   is_vision_model = False):
    """The automatic default wraps only the engine shape it was measured on: one synchronous text LLM
    serving 16-bit LoRA, no bitsandbytes / FP8 / other quantization, one GPU. "1" wraps every engine as before."""
    # All Unsloth Zoo code licensed under LGPLv3
    if not _merged_rollout_automatic(): return True
    if not enable_lora or use_async or use_engine or use_bitsandbytes or is_fp8 or is_vision_model: return False
    if engine_args.get("quantization", None) is not None: return False
    if int(engine_args.get("tensor_parallel_size", 1) or 1) != 1: return False
    if int(engine_args.get("pipeline_parallel_size", 1) or 1) != 1: return False
    return True
pass


def _merged_rollout_log_once(message):
    # All Unsloth Zoo code licensed under LGPLv3
    if message in _MERGED_ROLLOUT_LOGGED: return
    _MERGED_ROLLOUT_LOGGED.add(message)
    print(message)
pass


def _merged_rollout_lora_layers(model):
    # All Unsloth Zoo code licensed under LGPLv3
    return [
        module for module in model.modules()
        if isinstance(getattr(module, "lora_A", None), torch.nn.ModuleDict) and len(module.lora_A) != 0
    ]
pass


def _merged_rollout_lora_params(module):
    # All Unsloth Zoo code licensed under LGPLv3
    params = []
    for name in ("lora_A", "lora_B"):
        holder = getattr(module, name, None)
        if isinstance(holder, torch.nn.Module): params.extend(holder.parameters())
    return params
pass


def _merged_rollout_is_param_wrapper(module):
    """PEFT target_parameters LoRA (ParamWrapper): stacked MoE expert weights."""
    # All Unsloth Zoo code licensed under LGPLv3
    return isinstance(getattr(module, "parameter_name", None), str) and callable(getattr(module, "get_param", None))
pass


def _merged_rollout_base_weight(module):
    # All Unsloth Zoo code licensed under LGPLv3
    if _merged_rollout_is_param_wrapper(module):
        try: return module.get_param()
        except Exception: return None
    return getattr(getattr(module, "base_layer", None), "weight", None)
pass


def _merged_rollout_exact_possible():
    # All Unsloth Zoo code licensed under LGPLv3
    if os.environ.get("UNSLOTH_VLLM_MERGED_ROLLOUT_RESTORE", "auto").strip().lower() == "copy": return False
    from .merged_rollout_exact import triton as _triton
    return _triton is not None and torch.cuda.is_available()
pass


def _merged_rollout_layer_key(module):
    # All Unsloth Zoo code licensed under LGPLv3
    W = _merged_rollout_base_weight(module)
    lora_A = getattr(module, "lora_A", None)
    key = (
        id(module),
        tuple(id(p) for p in _merged_rollout_lora_params(module)),
        tuple(lora_A.keys()) if isinstance(lora_A, torch.nn.ModuleDict) else None,
        len(getattr(module, "merged_adapters", None) or ()),
        bool(getattr(module, "disable_adapters", False)),
        id(W),
    )
    if not isinstance(W, torch.Tensor): return key
    # _version counts in-place writes (a base reload); inference tensors have none.
    try: version = W._version
    except Exception: version = None
    return key + (W.data_ptr(), W.dtype, W.device, tuple(W.shape), tuple(W.stride()), W.requires_grad, version)
pass


class _MergedRolloutVerdict:
    # All Unsloth Zoo code licensed under LGPLv3
    __slots__ = ("reason", "adapters", "modules", "keys", "pins", "__weakref__")

    def __init__(self, model, modules, reason = None):
        self.reason = reason
        self.adapters = tuple(getattr(model, "peft_config", None) or ())
        self.modules = modules
        self.record()
    pass

    def record(self):
        self.keys = [_merged_rollout_layer_key(module) for module in self.modules]
        # Keep A / B alive so their ids in keys cannot be reused.
        self.pins = [_merged_rollout_lora_params(module) for module in self.modules]
    pass

    def is_valid_for(self, model):
        if tuple(getattr(model, "peft_config", None) or ()) != self.adapters: return False
        return [_merged_rollout_layer_key(module) for module in _merged_rollout_lora_layers(model)] == self.keys
pass


class _MergedRolloutState(_MergedRolloutVerdict):
    # All Unsloth Zoo code licensed under LGPLv3
    __slots__ = ("entries", "depth", "poisoned", "model_ref", "engine_ref", "stream", "host", "folded", "rest",
                 "exact_targets", "fixup")

    def __init__(self, model, entries):
        self.entries = entries   # (lora module, W the shared base weight, P its pristine copy on the host)
        self.stream = None       # side stream for the host to device restore
        self.host = None         # P's arena and its page-lock (unregistered before the arena is freed)
        self.folded = frozenset()  # module names folded; their LoRA tensors never go to vLLM
        self.rest = False        # other LoRA layers exist and are served by vLLM LoRA (attention mode)
        self.exact_targets = None  # exact mode (P is None): the folded targets until the unfold
        self.fixup = None        # exact mode: {"bad", "elements", "store_bytes"} of the last fold
        self.depth = 0
        self.poisoned = None     # set when the restore failed twice
        self.model_ref = weakref.ref(model)
        self.engine_ref = _merged_rollout_ref(getattr(model, "vllm_engine", None))
        # Every LoRA layer, folded or not: is_valid_for compares against all of them.
        super().__init__(model, _merged_rollout_lora_layers(model))
pass


def _merged_rollout_ref(obj):
    # All Unsloth Zoo code licensed under LGPLv3
    try: return weakref.ref(obj)
    except TypeError: return lambda: obj
pass


class _MergedLoRARequest:
    """Not a LoRARequest on purpose: if it reached vLLM unwrapped, vLLM fails loudly."""
    # All Unsloth Zoo code licensed under LGPLv3
    __slots__ = ("state", "save_directory")
    _unsloth_merged = True

    def __init__(self, state, save_directory):
        self.state = state
        self.save_directory = save_directory
    pass
    def __repr__(self):
        return f"_MergedLoRARequest(targets = {len(self.state.entries)})"
pass


def _vllm_mla_layers(vllm_model):
    """[(kv_b_proj weight, {name: tensor})] per vLLM MLA layer: its decode reads W_UK_T / W_UV (AITER: W_K / W_V)
    split off kv_b_proj.weight, held on the layer (vLLM >= 0.13) or its impl (0.11), never kv_b_proj itself."""
    # All Unsloth Zoo code licensed under LGPLv3
    layers = []
    if not isinstance(vllm_model, torch.nn.Module): return layers
    for module in vllm_model.modules():
        holders = [h for h in (module, getattr(module, "impl", None)) if h is not None]
        if not any(isinstance(getattr(h, "kv_lora_rank", None), int) for h in holders): continue
        derived, kv_b_proj = {}, None
        for holder in holders:
            if kv_b_proj is None: kv_b_proj = getattr(holder, "kv_b_proj", None)
            names = set(getattr(holder, "__dict__", ()))
            names.update(getattr(holder, "_parameters", None) or ())
            names.update(getattr(holder, "_buffers", None) or ())
            for name in names:
                if not name.startswith(("W_U", "W_K", "W_V")): continue
                value = getattr(holder, name, None)
                if isinstance(value, torch.Tensor):
                    derived[("impl." if holder is not module else "") + name] = value
        if len(derived) == 0: continue
        kv_b_proj = getattr(kv_b_proj, "base_layer", kv_b_proj)  # vLLM LoRA wrapper
        W = getattr(kv_b_proj, "weight", None)
        layers.append((W if isinstance(W, torch.Tensor) else None, derived))
    return layers
pass


def _tensor_within(t, W):
    """True when t is a view into W's own bytes (same storage, inside W's span)."""
    # All Unsloth Zoo code licensed under LGPLv3
    if t.untyped_storage().data_ptr() != W.untyped_storage().data_ptr(): return False
    if t.numel() == 0: return False
    start = W.data_ptr()
    end = start + W.numel() * W.element_size()
    last = t.data_ptr() + sum((n - 1) * s for n, s in zip(t.shape, t.stride())) * t.element_size()
    return start <= t.data_ptr() and last + t.element_size() <= end
pass


def _merged_rollout_mla_reason(name, W, mla_layers):
    """None when every MLA decode weight derived from this kv_b_proj is a view of W (unquantized), so a fold is seen."""
    # All Unsloth Zoo code licensed under LGPLv3
    consumers = [
        derived for kv_W, derived in mla_layers
        if kv_W is not None and kv_W.untyped_storage().data_ptr() == W.untyped_storage().data_ptr()
        and kv_W.data_ptr() == W.data_ptr()
    ]
    if len(consumers) == 0:
        return f"{name} is a kv_b_proj that no vLLM MLA layer could be confirmed to read in place"
    for derived in consumers:
        if not {"W_UK_T", "W_UV"} <= {key.rsplit(".", 1)[-1] for key in derived}:
            return f"{name} is an MLA kv_b_proj that vLLM decodes through {sorted(derived)}, not W_UK_T / W_UV"
        for key, value in derived.items():
            if not _tensor_within(value, W):
                return f"{name} is an MLA kv_b_proj whose vLLM decode weight {key} is a separate copy"
    return None
pass


def _merged_rollout_targets(model):
    """(targets, None) when the adapter can be folded, else (None, reason)."""
    # All Unsloth Zoo code licensed under LGPLv3
    if _is_bitsandbytes_quantized(model) or \
        getattr(getattr(model, "config", None), "quantization_config", None) is not None:
        return None, "the base model is quantized, so folding would need requantising"
    peft_config = getattr(model, "peft_config", None)
    if not isinstance(peft_config, dict) or list(peft_config) != [_MERGED_ROLLOUT_ADAPTER]:
        return None, f"the adapters are {list(peft_config or [])}, not ['{_MERGED_ROLLOUT_ADAPTER}']"
    config = peft_config[_MERGED_ROLLOUT_ADAPTER]
    if getattr(config, "trainable_token_indices", None):
        return None, "trainable_token_indices adapts the embeddings"
    attention_only = _merged_rollout_mode() == "attention"
    fold_experts = not attention_only and _merged_rollout_exact_possible()
    if getattr(config, "target_parameters", None) and not attention_only and not fold_experts:
        return None, (
            "target_parameters (MoE expert LoRA) is only folded by the exact fold (CUDA + Triton); "
            "try UNSLOTH_VLLM_MERGED_ROLLOUT=attention"
        )

    adapter = _MERGED_ROLLOUT_ADAPTER
    targets = []
    for name, module in model.named_modules():
        if len(getattr(module, "modules_to_save", None) or ()) != 0:
            return None, f"{name} is a modules_to_save copy"
        if len(getattr(module, "lora_embedding_A", None) or ()) != 0:
            return None, f"{name} has an embedding LoRA"
        lora_A = getattr(module, "lora_A", None)
        if not isinstance(lora_A, torch.nn.ModuleDict) or len(lora_A) == 0: continue
        # Attention mode: everything else is served by vLLM LoRA, so it is not checked here.
        if attention_only and (not _MERGED_ROLLOUT_ATTENTION.search(name) or _MERGED_ROLLOUT_NON_LANGUAGE.search(name)):
            continue

        if _merged_rollout_is_param_wrapper(module):
            reason = _merged_rollout_expert_refusal(name, module, adapter, fold_experts)
            if reason is not None: return None, reason
            targets.append((name, module, module.get_param()))
            continue
        if _is_moe_expert_lora_key(name + ".lora_A.weight"):
            return None, f"{name} is a MoE expert LoRA"
        if _MERGED_ROLLOUT_NON_LANGUAGE.search(name):
            return None, f"{name} is on the vision / audio tower or projector"
        leaf = name.rsplit(".", 1)[-1]
        if leaf in _MERGED_ROLLOUT_EMBEDDING_LEAVES:
            return None, f"{name} is an embedding or lm_head (possibly tied)"
        if tuple(lora_A.keys()) != (adapter,):
            return None, f"{name} holds adapters {list(lora_A.keys())}"
        if len(getattr(module, "merged_adapters", None) or ()) != 0:
            return None, f"{name} already has a PEFT-merged adapter"
        if getattr(module, "disable_adapters", False):
            return None, f"{name} has its adapters disabled"
        if getattr(module, "use_dora", {}).get(adapter, False):
            return None, f"{name} uses DoRA, which is not a plain low-rank delta"
        # PEFT >= 0.18 lora_variant (aLoRA, Arrow, QALoRA, ...) is not W + s * B @ A.
        variant = (getattr(module, "lora_variant", None) or {}).get(adapter, None)
        if variant is not None:
            return None, f"{name} uses the PEFT LoRA variant {type(variant).__name__}"
        if getattr(module, "lora_bias", {}).get(adapter, False):
            return None, f"{name} uses lora_bias, which adds a bias term"
        if getattr(module, "fan_in_fan_out", False):
            return None, f"{name} uses fan_in_fan_out"
        lora_B = getattr(module, "lora_B", {})
        if type(lora_A[adapter]) is not torch.nn.Linear or \
            type(lora_B[adapter] if adapter in lora_B else None) is not torch.nn.Linear:
            return None, f"{name} is not a plain Linear LoRA"
        scaling = getattr(module, "scaling", {}).get(adapter, None)
        if isinstance(scaling, bool) or not isinstance(scaling, (int, float)):
            return None, f"{name} has a non-scalar LoRA scaling"
        base_layer = getattr(module, "base_layer", None)
        W = getattr(base_layer, "weight", None)
        if not isinstance(base_layer, torch.nn.Linear) or not isinstance(W, torch.Tensor):
            return None, f"{name} is not a dense Linear"
        if W.dtype not in (torch.bfloat16, torch.float16):
            return None, f"{name} base weight is {W.dtype}, not 16-bit"
        if W.requires_grad:
            return None, f"{name} base weight is trainable"
        targets.append((name, module, W))
    pass
    if len(targets) == 0:
        return None, "there are no attention LoRA layers" if attention_only else "there are no LoRA Linear layers"

    # Each fold starts from P: two LoRA layers sharing a base weight would overwrite each other.
    seen = set()
    for name, module, W in targets:
        key = (W.untyped_storage().data_ptr(), W.storage_offset(), tuple(W.shape), tuple(W.stride()))
        if key in seen:
            return None, f"{name} shares its base weight with another LoRA layer"
        seen.add(key)

    # The fold must land in the exact storage vLLM reads, or vLLM samples the base.
    vllm_model = _get_vllm_lora_model(model)
    if vllm_model is None:
        return None, "the vLLM model could not be inspected to confirm shared weights"
    get_language_model = getattr(vllm_model, "get_language_model", None)
    if callable(get_language_model):
        try: language_model = get_language_model()
        except Exception: language_model = None
        if isinstance(language_model, torch.nn.Module): vllm_model = language_model
    storages = {
        t.untyped_storage().data_ptr()
        for t in itertools.chain(vllm_model.parameters(), vllm_model.buffers())
    }
    for name, module, W in targets:
        if W.untyped_storage().data_ptr() not in storages:
            return None, f"{name} does not share storage with the vLLM engine"
    mla_layers = None
    for name, module, W in targets:
        if name.rsplit(".", 1)[-1] != "kv_b_proj": continue
        if mla_layers is None: mla_layers = _vllm_mla_layers(vllm_model)
        reason = _merged_rollout_mla_reason(name, W, mla_layers)
        if reason is not None: return None, reason
    return targets, None
pass


def _lora_is_sharded(model):
    """True when FSDP2 holds the adapters as DTensors. Only True is cached: sharding happens after load."""
    # All Unsloth Zoo code licensed under LGPLv3
    if model.__dict__.get("_unsloth_lora_is_sharded"): return True
    # DTensors need a process group, so a single process never walks the parameters.
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return False
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        return False
    # Any adapter decides; one left out of FSDP2 ignored_params stays plain; slots cached once.
    if not isinstance(model, torch.nn.Module):
        return any(isinstance(p, DTensor) for n, p in model.named_parameters() if _LORA_KEY_RE.search(n))
    slots = model.__dict__.get("_unsloth_lora_slots")
    if slots is None:
        slots = []
        for n, _ in model.named_parameters():
            if _LORA_KEY_RE.search(n):
                owner, _, key = n.rpartition(".")
                slots.append((model.get_submodule(owner), key))
        if slots:  # no adapters yet: look again next call
            model.__dict__["_unsloth_lora_slots"] = slots
    sharded = any(isinstance(owner._parameters.get(key), DTensor) for owner, key in slots)
    if sharded: model.__dict__["_unsloth_lora_is_sharded"] = True
    return sharded
pass


def _lora_modules_state_dict(model, key_re = _LORA_KEY_RE):
    """model.state_dict() over the adapter subtrees only: skips each bnb Linear4bit QuantState
    pack (a GPU sync), keeps LoRA module hooks (stacked MoE LoRA emits per-expert keys there)."""
    # All Unsloth Zoo code licensed under LGPLv3
    if not isinstance(model, torch.nn.Module): return model.state_dict()
    out = OrderedDict()
    roots = []
    for name, module in model.named_modules(remove_duplicate = False):
        if not key_re.search(name):
            continue
        if any(name.startswith(r + ".") for r in roots[-1:]):
            continue
        roots.append(name)
        module.state_dict(destination = out, prefix = name + ".")
    return out
pass


def _save_lora_state_dict(model):
    """All PEFT adapter tensors for save_lora: LoRA A/B (incl. embeddings), DoRA magnitude,
    modules_to_save, and trainable_token_indices deltas, without packing bnb Linear4bit base layers."""
    # All Unsloth Zoo code licensed under LGPLv3
    def adapter_items(state_dict):
        return {k: v for k, v in state_dict.items() if _SAVE_LORA_KEY_RE.search(k)}
    if not _lora_is_sharded(model):
        return adapter_items(_lora_modules_state_dict(model, key_re = _SAVE_LORA_KEY_RE))
    _merged_rollout_log_once(
        "Unsloth: native FSDP2 gathers the LoRA adapters across ranks for save_lora / load_lora, "
        "so every rank must call them (a call on rank 0 alone waits for the others)."
    )
    from .coalesced_gather import coalesced_full_tensors
    with torch.inference_mode(False), torch.no_grad():
        items = adapter_items(_lora_modules_state_dict(model, key_re = _SAVE_LORA_KEY_RE))
        return {
            k: v.detach() for k, v in zip(items.keys(), coalesced_full_tensors(items.values()))
        }
pass


def _expert_parallel_full_lora(model, state_dict):
    """This rank's expert LoRA, zero-padded to the 1-GPU shape (no collective); vLLM reads only its own experts' rows."""
    # All Unsloth Zoo code licensed under LGPLv3
    if not isinstance(model, torch.nn.Module) or model.__dict__.get("_unsloth_ep", None) is None:
        return state_dict
    ep_native = sys.modules.get("unsloth.models.ep_native", None)
    full = getattr(ep_native, "ep_rank_local_full_lora", None)
    if full is None:
        raise RuntimeError(
            "Unsloth: this model is expert parallel, but unsloth has no rank-local LoRA sync for vLLM; "
            "upgrade unsloth (pip install --upgrade unsloth)."
        )
    engine = getattr(model, "vllm_engine", None)
    if engine is not None and getattr(engine, "_unsloth_expert_parallel", None) is None:
        raise RuntimeError(
            "Unsloth: this model is expert parallel, but its vLLM engine holds every expert; "
            "the LoRA sync would send one rank's experts. Load with fast_inference = True under UNSLOTH_EP_SIZE."
        )
    if engine is not None and _vllm_takes_rank_local_expert_lora(model) and \
        "rank_local" in inspect.signature(full).parameters:
        return full(model, state_dict, rank_local = True)
    return full(model, state_dict)
pass


EP_VLLM_RANK_LOCAL_STACKS = [0]


class _RankLocalExpertView:
    """Wraps a rank-local FusedMoE3DWithLoRA so vLLM's expert slice covers the whole tensor."""
    def __init__(self, module): self.__dict__["_module"] = module
    def __getattr__(self, name): return getattr(self.__dict__["_module"], name)
    @property
    def global_num_experts(self): return self.__dict__["_module"].local_num_experts
    @property
    def ep_rank(self): return 0
pass


def _rank_local_expert_lora(manager, lora_model, module, module_name):
    local, total = getattr(module, "local_num_experts", None), getattr(module, "global_num_experts", None)
    if not getattr(module, "use_ep", False) or not isinstance(local, int) or local == total: return False
    pairs = [manager._get_lora_layer_weights(lora_model, module_name + suffix) for suffix in (".base_layer", "")]
    if any(p is None or not torch.is_tensor(p.lora_a) or not torch.is_tensor(p.lora_b) for p in pairs): return False
    shapes = [(p.lora_a.shape[0], p.lora_b.shape[-1]) for p in pairs]
    rank = pairs[1].rank
    if all(s == (rank * local, rank * local) for s in shapes): return True
    if all(s == (rank * total, rank * total) for s in shapes): return False
    raise RuntimeError(
        f"Unsloth: the expert LoRA for {module_name} mixes rank-local and full expert shapes {shapes} (r = {rank}, "
        f"{local} of {total} experts)."
    )
pass


def _vllm_takes_rank_local_expert_lora(model):
    if os.environ.get("UNSLOTH_EP_VLLM_RANK_LOCAL_LORA", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    manager = _get_vllm_lora_manager(model)
    if manager is None or getattr(manager, "_is_3d_moe_model", False) is not True: return False
    stack = getattr(type(manager), "_stack_moe_lora_weights", None)
    if stack is None or not callable(getattr(manager, "_get_lora_layer_weights", None)): return False
    import torch.distributed as dist
    if not dist.is_initialized(): return False
    rank = dist.get_rank()
    experts = [m for m in manager.modules.values() if hasattr(m, "w13_lora_a_stacked") and hasattr(m, "local_num_experts")]
    if len(experts) == 0: return False
    for m in experts:
        try:
            local, total, ep_rank = m.local_num_experts, m.global_num_experts, m.ep_rank
        except Exception:
            return False
        if not getattr(m, "use_ep", False) or local * dist.get_world_size() != total or ep_rank != rank:
            return False
        if m.w13_lora_a_stacked[0].shape[1] != local: return False
    if not getattr(manager.__dict__.get("_stack_moe_lora_weights"), "_unsloth_rank_local", False):
        def _stack_moe_lora_weights(lora_model, module, module_name):
            if _rank_local_expert_lora(manager, lora_model, module, module_name):
                EP_VLLM_RANK_LOCAL_STACKS[0] += 1
                module = _RankLocalExpertView(module)
            return stack(manager, lora_model, module, module_name)
        _stack_moe_lora_weights._unsloth_rank_local = True
        manager._stack_moe_lora_weights = _stack_moe_lora_weights
    return True
pass


def _fsdp2_merged_rollout_requested():
    """Opt-in: under native FSDP2, fold gathered adapters into the shared base instead of vLLM LoRA."""
    # All Unsloth Zoo code licensed under LGPLv3
    return os.environ.get("UNSLOTH_FSDP2_MERGED_ROLLOUT", "0").strip().lower() in ("1", "true", "yes", "on")
pass


# lora module -> (full A, full B, shard versions at the gather)
_FSDP2_GATHERED_AB = weakref.WeakKeyDictionary()


def _local_version(param):
    """Both counters needed: non-foreach steps bump the DTensor's, foreach / fused AdamW only _local_tensor's."""
    # All Unsloth Zoo code licensed under LGPLv3
    out = [id(param)]
    for t in (param, getattr(param, "_local_tensor", None)):
        try: out.append(None if t is None else t._version)
        except Exception: out.append(None)
    return tuple(out)
pass


def _merged_rollout_adapter_weights(module, adapter):
    """Under FSDP2 use load_lora's gathered copies (never gather here: one rank's fold must not wait for peers)."""
    # All Unsloth Zoo code licensed under LGPLv3
    A = module.lora_A[adapter].weight
    B = module.lora_B[adapter].weight
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        return A, B
    if not (isinstance(A, DTensor) or isinstance(B, DTensor)): return A, B
    entry = _FSDP2_GATHERED_AB.get(module)
    if entry is None or entry[2] != (_local_version(A), _local_version(B)):
        raise RuntimeError(
            "Unsloth: an FSDP2 merged-weight rollout found no up-to-date gathered adapter. Call "
            "model.load_lora(..., load_tensors = True) on every rank right before generate."
        )
    return entry[0], entry[1]
pass


def _lora_state_dict(model, reuse_gathered = False):
    """Full lora_A / lora_B tensors. Under FSDP2: gathered (collective on every rank), and taken outside
    inference mode, where FSDP2 state_dict fails with "Cannot set version_counter for inference tensor".
    reuse_gathered: return load_lora's cached gather, no collective (used inside one rank's generate)."""
    # All Unsloth Zoo code licensed under LGPLv3
    def lora_items(state_dict):
        return {k: v for k, v in state_dict.items() if _LORA_KEY_RE.search(k)}
    if not _lora_is_sharded(model):
        return lora_items(_lora_modules_state_dict(model))
    _merged_rollout_log_once(
        "Unsloth: native FSDP2 gathers the LoRA adapters across ranks for save_lora / load_lora, "
        "so every rank must call them (a call on rank 0 alone waits for the others)."
    )
    cache = _fsdp2_merged_rollout_requested() and isinstance(model, torch.nn.Module)
    if cache:
        slots = model.__dict__.get("_unsloth_lora_slots") or ()
        versions = tuple(_local_version(owner._parameters.get(key)) for owner, key in slots)
        cached = model.__dict__.get("_unsloth_fsdp2_lora_gather")
        if reuse_gathered:
            if cached is None or cached[0] != versions:
                raise RuntimeError(
                    "Unsloth: no up-to-date FSDP2 gather of the adapters (none yet, or an optimizer step since); "
                    "call model.load_lora(..., load_tensors = True) on every rank right before generate."
                )
            return dict(cached[1])
    # Not model.state_dict(): it packs every bnb QuantState (a host sync per 4-bit layer). FSDP2's pre-save hook is on lora_A / lora_B, so it still runs.
    from .coalesced_gather import coalesced_full_tensors
    with torch.inference_mode(False), torch.no_grad():
        items = lora_items(_lora_modules_state_dict(model))
        gathered = {
            k: v.detach() for k, v in zip(items.keys(), coalesced_full_tensors(items.values()))
        }
    if cache:
        for name, module in model.named_modules():
            lora_A, lora_B = getattr(module, "lora_A", None), getattr(module, "lora_B", None)
            if not isinstance(lora_A, torch.nn.ModuleDict) or not isinstance(lora_B, torch.nn.ModuleDict): continue
            for adapter in lora_A.keys():
                kA, kB = f"{name}.lora_A.{adapter}.weight", f"{name}.lora_B.{adapter}.weight"
                if kA in gathered and kB in gathered and adapter in lora_B:
                    _FSDP2_GATHERED_AB[module] = (
                        gathered[kA], gathered[kB],
                        (_local_version(lora_A[adapter].weight), _local_version(lora_B[adapter].weight)),
                    )
        # After the gather: its pre-save hooks swap unsharded parameters (reshard_after_forward=False) back to DTensors.
        versions = tuple(_local_version(owner._parameters.get(key)) for owner, key in slots)
        model.__dict__["_unsloth_fsdp2_lora_gather"] = (versions, gathered)
    return gathered
pass


def prepare_merged_rollout(model):
    # All Unsloth Zoo code licensed under LGPLv3
    if not _merged_rollout_enabled(): return None
    if _lora_is_sharded(model) and not _fsdp2_merged_rollout_requested():
        # Fold needs whole deltas; vLLM LoRA serves the gathered adapters instead.
        if getattr(getattr(model, "vllm_engine", None), "_unsloth_merged_rollout_wrapped", False):
            _merged_rollout_log_once(
                "Unsloth: merged-weight vLLM rollouts are off under native FSDP2 (sharded adapters); "
                "vLLM LoRA serves the gathered adapters instead."
            )
        return None
    with _MERGED_ROLLOUT_LOCK:
        return _prepare_merged_rollout_locked(model)
pass


def _prepare_merged_rollout_locked(model):
    # All Unsloth Zoo code licensed under LGPLv3
    cached = getattr(model, "_unsloth_merged_rollout_state", None)
    if isinstance(cached, _MergedRolloutState):
        if cached.poisoned is not None:
            raise RuntimeError(
                "Unsloth: a merged-weight rollout could not restore the base weights "
                f"({cached.poisoned}); the training weights may still hold the folded adapter. "
                "Reload the model, or unset UNSLOTH_VLLM_MERGED_ROLLOUT."
            )
        if cached.depth != 0 or cached.is_valid_for(model): return cached
    elif isinstance(cached, _MergedRolloutVerdict) and cached.is_valid_for(model):
        return None
    model._unsloth_merged_rollout_state = cached = None

    targets, reason, entries = None, None, None
    automatic = _merged_rollout_automatic()
    quiet = False
    if not getattr(getattr(model, "vllm_engine", None), "_unsloth_merged_rollout_wrapped", False):
        reason = "the vLLM engine was not wrapped (set UNSLOTH_VLLM_MERGED_ROLLOUT before loading the model)"
        # The automatic default declined this engine at load (quantized, async, ...): nothing to say.
        quiet = automatic
    else:
        targets, reason = _merged_rollout_targets(model)
    # DeepSeek-V4.1 has no vLLM LoRA fallback (see _check_lora_is_servable), so the default folds its experts too.
    if reason is None and automatic and not is_deepseek_v41_config(getattr(model, "config", None)) \
        and any(_merged_rollout_is_param_wrapper(module) for _, module, _ in targets):
        reason = "the automatic default does not fold MoE expert LoRA (set UNSLOTH_VLLM_MERGED_ROLLOUT=1 to force it)"
    if reason is None:
        if _merged_rollout_use_exact(targets):
            entries = ([(module, W, None) for _, module, W in targets], None)
        elif any(_merged_rollout_is_param_wrapper(module) for _, module, _ in targets):
            reason = "MoE expert LoRA folds only with the exact fold, which needs every folded weight on one CUDA device"
        elif automatic:
            # The pinned copy costs a full host copy of the folded weights: opt-in only.
            reason = (
                "the exact in-place fold is unavailable and the automatic default does not pin a host copy "
                "(set UNSLOTH_VLLM_MERGED_ROLLOUT=1 to use the pinned copy)"
            )
        else:
            entries, reason = _merged_rollout_host_copies(targets)
    if reason is not None:
        modules = _merged_rollout_lora_layers(model)
        model._unsloth_merged_rollout_state = _MergedRolloutVerdict(model, modules, reason)
        if not quiet:
            _merged_rollout_log_once(
                f"Unsloth: merged-weight rollouts (automatic) are not used because {reason}; generating with vLLM LoRA."
                if automatic else
                f"Unsloth: UNSLOTH_VLLM_MERGED_ROLLOUT is on but falling back to vLLM LoRA (punica) because {reason}."
            )
        return None
    entries, host = entries
    state = _MergedRolloutState(model, entries)
    state.host = host
    state.folded = frozenset(name for name, _, _ in targets)
    folded_ids = {id(module) for _, module, _ in targets}
    state.rest = any(id(module) not in folded_ids for module in _merged_rollout_lora_layers(model))
    model._unsloth_merged_rollout_state = state
    rest = "; the other LoRA layers stay on vLLM LoRA" if state.rest else ""
    if entries[0][2] is None:
        how = "exact fold / unfold, no pristine copy (only non-round-tripping elements are kept, in pinned host memory)"
    else:
        nbytes = sum(P.numel() * P.element_size() for _, _, P in entries)
        pinned = "pinned" if getattr(entries[0][2], "is_pinned", lambda: False)() else "pageable"
        how = f"pristine copy is {nbytes / 1024**3:.2f} GB of {pinned} host memory (no extra GPU memory)"
    _merged_rollout_log_once(
        f"Unsloth: Merged-weight rollouts on ({_merged_rollout_mode()}{', automatic' if _merged_rollout_automatic() else ''}): folding the adapter into {len(entries)} "
        f"shared weights{rest}; {how}."
    )
    return state
pass


def _merged_rollout_host_copies(targets):
    """P for each W in one exact-size host arena, page-locked in place when RAM allows.
    Host, not GPU: a GPU copy would come out of the training headroom vLLM leaves."""
    # All Unsloth Zoo code licensed under LGPLv3
    from .block_swap import _Registered, _pin_budget
    align = 64
    layout, total = [], 0
    for _, module, W in targets:
        layout.append((module, W, total))
        total += -(-W.numel() * W.element_size() // align) * align
    on_host = all(W.device.type == "cpu" for _, W, _ in layout)
    budget = _pin_budget()
    if not on_host and total > budget:
        return None, (
            f"the pristine host copy ({total / 1024**3:.2f} GB) does not fit in free host RAM "
            f"({max(budget, 0) / 1024**3:.2f} GB after the reserve)"
        )
    try:
        arena = torch.empty(total, dtype = torch.uint8, device = "cpu")
    except (RuntimeError, MemoryError):
        return None, f"the pristine host copy ({total / 1024**3:.2f} GB) could not be allocated"
    keep = [arena]
    if not on_host and os.environ.get("UNSLOTH_DISABLE_PINNED_MEMORY", "0") != "1":
        try: keep.append(_Registered(arena, total))
        except Exception: pass
    entries = []
    with torch.no_grad():
        for module, W, offset in layout:
            nbytes = W.numel() * W.element_size()
            P = arena[offset:offset + nbytes].view(W.dtype).view(W.shape)
            P.copy_(W.detach())
            entries.append((module, W, P))
    return (entries, keep), None
pass


def _merged_rollout_synchronize(state):
    # Order fold / vLLM reads / restore / lock release in case the engine uses another stream.
    # All Unsloth Zoo code licensed under LGPLv3
    if not state.entries: return
    device = state.entries[0][1].device
    synchronize = getattr(getattr(torch, device.type, None), "synchronize", None)
    if device.type != "cpu" and synchronize is not None: synchronize(device)
pass


def _merged_rollout_sample(W):
    # All Unsloth Zoo code licensed under LGPLv3
    rows, cols = W.shape
    parts = [W[0], W[rows // 2], W[-1], W[:, 0], W[:, cols // 2], W[:, -1], W.diagonal()]
    return [part.view(torch.int16) for part in parts]
pass


def _merged_rollout_refresh_pristine(state):
    """Bit-exact sample check of W vs P: catches base reloads that skip _version
    (load_weights into inference tensors, .data writes), then re-copies P from W."""
    # All Unsloth Zoo code licensed under LGPLv3
    if state.entries[0][2] is None: return False   # exact mode folds whatever W is
    sample_W, sample_P = [], []
    for _, W, P in state.entries:
        sample_W.extend(_merged_rollout_sample(W))
        sample_P.extend(_merged_rollout_sample(P))
    if torch.equal(torch.cat(sample_W).cpu(), torch.cat(sample_P)): return False
    for _, W, P in state.entries: P.copy_(W)
    _merged_rollout_log_once(
        "Unsloth: the base weights were rewritten outside autograd (e.g. a vLLM weight reload); "
        "refreshed the merged-rollout pristine copy from them."
    )
    return True
pass


_MERGED_ROLLOUT_FOLD_CHUNK_BYTES = 64 << 20


def _merged_rollout_fold(W, module, adapter):
    """W = round(W + s * B @ A) once: fp32 row chunks, because CUDA bf16 addmm rounds
    s * B @ A to bf16 before adding W (two roundings)."""
    # All Unsloth Zoo code licensed under LGPLv3
    A, B = _merged_rollout_adapter_weights(module, adapter)
    A = A.to(W.dtype).float()
    B = B.to(W.dtype).float()
    s = module.scaling[adapter]
    rows = max(1, _MERGED_ROLLOUT_FOLD_CHUNK_BYTES // (4 * W.shape[1]))
    for start in range(0, W.shape[0], rows):
        part = W[start:start + rows]
        part.copy_(torch.addmm(part.float(), B[start:start + rows], A, alpha = s))
pass


def _merged_rollout_device_module(device):
    # All Unsloth Zoo code licensed under LGPLv3
    if device.type == "cpu": return None
    module = getattr(torch, device.type, None)
    if all(hasattr(module, name) for name in ("Stream", "current_stream", "stream")): return module
    return None
pass


def _merged_rollout_copy_back(state):
    """Streams P host -> W on a side stream; the current stream waits on it, the host does not.
    A copy, never W -= s * B @ A, so the restore is bit exact."""
    # All Unsloth Zoo code licensed under LGPLv3
    device = state.entries[0][1].device
    module = _merged_rollout_device_module(device)
    if module is None:
        for _, W, P in state.entries: W.copy_(P)
        return
    if state.stream is None: state.stream = module.Stream(device = device)
    current = module.current_stream(device)
    state.stream.wait_stream(current)
    with module.stream(state.stream):
        for _, W, P in state.entries: W.copy_(P, non_blocking = True)
    current.wait_stream(state.stream)
pass


def _merged_rollout_wait_restore(state):
    # A fold on another thread's stream must not start before the last restore lands.
    # All Unsloth Zoo code licensed under LGPLv3
    if state.stream is None: return
    device = state.entries[0][1].device
    _merged_rollout_device_module(device).current_stream(device).wait_stream(state.stream)
pass


def _merged_rollout_use_exact(targets):
    # All Unsloth Zoo code licensed under LGPLv3
    if os.environ.get("UNSLOTH_VLLM_MERGED_ROLLOUT_RESTORE", "auto").strip().lower() == "copy": return False
    from .merged_rollout_exact import exact_merge_available, exact_merge_failure
    # One stream, one host sync per fold: the kernel path assumes a single device.
    if len({W.device for _, _, W in targets}) != 1: return False
    for _, _, W in targets:
        if not exact_merge_available(W.device, W.dtype):
            failure = exact_merge_failure(W.device, W.dtype) if W.device.type == "cuda" else None
            if failure is not None:
                _merged_rollout_log_once(f"Unsloth: exact merged rollout self-check failed ({failure}); using the pinned copy.")
            return False
    return True
pass


def _merged_rollout_expert_refusal(name, module, adapter, fold_experts):
    """Why a ParamWrapper (stacked expert) LoRA cannot be folded, or None."""
    # All Unsloth Zoo code licensed under LGPLv3
    if not fold_experts:
        return f"{name} is a MoE expert LoRA, only folded by the exact fold (CUDA + Triton)"
    if tuple(module.lora_A.keys()) != (adapter,):
        return f"{name} holds adapters {list(module.lora_A.keys())}"
    if len(getattr(module, "merged_adapters", None) or ()) != 0:
        return f"{name} already has a PEFT-merged adapter"
    if getattr(module, "disable_adapters", False):
        return f"{name} has its adapters disabled"
    if getattr(module, "lora_bias", {}).get(adapter, False):
        return f"{name} uses lora_bias, which adds a bias term"
    scaling = getattr(module, "scaling", {}).get(adapter, None)
    if isinstance(scaling, bool) or not isinstance(scaling, (int, float)):
        return f"{name} has a non-scalar LoRA scaling"
    W = _merged_rollout_base_weight(module)
    if not isinstance(W, torch.Tensor) or W.dim() != 3 or getattr(module, "num_experts", 1) != W.shape[0]:
        return f"{name} is not a stacked [experts, out, in] weight"
    if W.dtype not in (torch.bfloat16, torch.float16):
        return f"{name} base weight is {W.dtype}, not 16-bit"
    if W.requires_grad:
        return f"{name} base weight is trainable"
    if W.device.type != "cuda":
        return f"{name} is on {W.device.type}, and experts are only folded on CUDA"
    from .merged_rollout_exact import exact_merge_available
    if not exact_merge_available(W.device, W.dtype):
        return f"{name} is a MoE expert LoRA and the exact fold self-check failed on this GPU"
    return None
pass


def _merged_rollout_exact_target(ExactFoldTarget, module, W, adapter):
    """[E, N, K] view of W with per-expert A_e [R, K] and B_e [N, R].

    Dense: E = 1. PEFT target_parameters (ParamWrapper): A is [r * E, in] grouped by expert,
    B is [out, r * E] rank-major (B.reshape(out, r, E)[:, :, e] is B_e) or, under
    UNSLOTH_MOE_LORA_B_LAYOUT=grouped_by_expert, B.reshape(out, E, r)[:, e]; W is
    [E, out, in] when PEFT swapped its in / out features, else [E, in, out].
    """
    # All Unsloth Zoo code licensed under LGPLv3
    A, B = _merged_rollout_adapter_weights(module, adapter)
    A = A.to(W.dtype)
    B = B.to(W.dtype)
    if not _merged_rollout_is_param_wrapper(module):
        return ExactFoldTarget(W.unsqueeze(0), A.unsqueeze(0), B.unsqueeze(0), module.scaling[adapter])
    E = W.shape[0]
    rank = A.shape[0] // E
    from unsloth_zoo.temporary_patches.moe_utils import moe_lora_b_layout_for_wrapper, LORA_B_LAYOUT_RANK_MAJOR
    a = A.reshape(E, rank, A.shape[1])
    if moe_lora_b_layout_for_wrapper(module, adapter) == LORA_B_LAYOUT_RANK_MAJOR:
        b = B.reshape(B.shape[0], rank, E).permute(2, 0, 1)
    else:
        b = B.reshape(B.shape[0], E, rank).permute(1, 0, 2)
    w = W if getattr(module, "_did_swap_in_out_features", False) else W.transpose(1, 2)
    return ExactFoldTarget(w, a, b, module.scaling[adapter])
pass


def _merged_rollout_exact_fold(state, adapter):
    """Fold in place with the exact kernel; the fix-up store streams to pinned host memory."""
    # All Unsloth Zoo code licensed under LGPLv3
    from .merged_rollout_exact import ExactFoldTarget, exact_fold
    device = state.entries[0][1].device
    if state.stream is None: state.stream = torch.cuda.Stream(device = device)
    # A / B are cast once and held until the unfold, so the delta is recomputed from the same bits.
    targets = [_merged_rollout_exact_target(ExactFoldTarget, module, W, adapter) for module, W, _ in state.entries]
    state.exact_targets = targets
    state.fixup = exact_fold(targets, stream = state.stream)
    _merged_rollout_log_once(
        f"Unsloth: exact merged rollout restores {state.fixup['bad']:,} of {state.fixup['elements']:,} weights "
        f"({100 * state.fixup['bad'] / max(state.fixup['elements'], 1):.2f}%) from a "
        f"{state.fixup.get('store_bytes', 0) / 2**20:.1f} MB host store."
    )
pass


def _merged_rollout_restore(state):
    """Copy W back from P, retried once (idempotent); two failures poison the state.
    Exact mode unfolds once: an unfold is not idempotent, so any failure poisons, except an out-of-memory error raised
    before any weight changed (retried once)."""
    # All Unsloth Zoo code licensed under LGPLv3
    if state.entries and state.entries[0][2] is None:
        from .merged_rollout_exact import exact_unfold
        targets, state.exact_targets = state.exact_targets, None
        # Failed while building the targets: no kernel ran, nothing to undo.
        if targets is None: return
        try:
            _merged_rollout_synchronize(state)
            with torch.inference_mode():
                retry = False
                try:
                    exact_unfold(targets, stream = state.stream)
                except torch.cuda.OutOfMemoryError:
                    # OOM before any in-place write (no target restoring): safe to retry once.
                    if any(t.restoring for t in targets): raise
                    retry = True
                if retry:
                    # Outside the handler, so the failed attempt's traceback (and the scratch its frames hold) is freed.
                    torch.cuda.empty_cache()
                    exact_unfold(targets, stream = state.stream)
            state.record()
        except BaseException as error:
            state.poisoned = repr(error)
            raise RuntimeError(
                "Unsloth: an exact merged-weight rollout could not restore the base weights; "
                "the training weights may still hold the folded adapter. Reload the model."
            ) from error
        return
    first_error = None
    for _ in range(2):
        try:
            _merged_rollout_synchronize(state)
            with torch.inference_mode():
                _merged_rollout_copy_back(state)
            state.record()
            break
        except BaseException as error:
            if first_error is None: first_error = error
    else:
        state.poisoned = repr(first_error)
        raise RuntimeError(
            "Unsloth: a merged-weight rollout could not restore the base weights; "
            "the training weights may still hold the folded adapter."
        ) from first_error
    if first_error is not None: raise first_error
pass


@contextlib.contextmanager
def merged_rollout(state):
    """Re-entrant (chat -> generate): only the outermost call folds and restores."""
    # All Unsloth Zoo code licensed under LGPLv3
    with _MERGED_ROLLOUT_LOCK:
        if state.poisoned is not None:
            raise RuntimeError(
                f"Unsloth: the merged-weight rollout state is unusable after a failed restore ({state.poisoned})."
            )
        outermost = state.depth == 0
        state.depth += 1
        adapter = _MERGED_ROLLOUT_ADAPTER
        try:
            if outermost:
                with torch.inference_mode():
                    _merged_rollout_wait_restore(state)
                    if state.entries[0][2] is None:
                        _merged_rollout_exact_fold(state, adapter)
                    else:
                        _merged_rollout_refresh_pristine(state)
                        # W == P bit for bit here (restored, and sample-checked above).
                        for module, W, P in state.entries:
                            _merged_rollout_fold(W, module, adapter)
                _merged_rollout_synchronize(state)
                _MERGED_ROLLOUT_STATS["folds"] += 1
            yield
        finally:
            state.depth -= 1
            if outermost: _merged_rollout_restore(state)
    pass
pass


def _reset_merged_rollout_prefix_cache(llm):
    # lora_request = None makes folded KV hash as base KV, so reset around the fold; unconfirmed = False.
    # All Unsloth Zoo code licensed under LGPLv3
    reset = getattr(llm, "reset_prefix_cache", None)
    if reset is None: return False
    try:
        result = reset()
    except Exception:
        return False
    if result is None:
        # vLLM 0.11.x LLM / LLMEngine / EngineCore drop the scheduler's bool; ask it directly.
        try: result = llm.llm_engine.engine_core.engine_core.scheduler.reset_prefix_cache()
        except Exception: result = None
    return bool(result)
pass


def _merged_rollout_clean_cache(llm):
    """A failed post-restore reset leaves folded KV under base hashes: reset or refuse to run."""
    # All Unsloth Zoo code licensed under LGPLv3
    if not getattr(llm, "_unsloth_merged_rollout_dirty", False): return False
    if not _reset_merged_rollout_prefix_cache(llm):
        raise RuntimeError(
            "Unsloth: vLLM's prefix cache still holds KV blocks computed with merged adapter weights "
            "under base-model hashes, and resetting it failed again, so this call could reuse them. "
            "Retry once the engine is idle, or unset UNSLOTH_VLLM_MERGED_ROLLOUT and reload."
        )
    llm._unsloth_merged_rollout_dirty = False
    return True
pass


def _merged_rollout_require_attention_folded(keys):
    """Attention mode built vLLM without attention LoRA: a request carrying it would be ignored."""
    # All Unsloth Zoo code licensed under LGPLv3
    attention = [
        k for k in keys
        if _MERGED_ROLLOUT_ATTENTION.search(re.split(r"\.lora_[AB]\.", k)[0]) and not _MERGED_ROLLOUT_NON_LANGUAGE.search(k)
    ]
    if attention:
        raise RuntimeError(
            "Unsloth: UNSLOTH_VLLM_MERGED_ROLLOUT=attention started vLLM without LoRA on attention, so attention "
            f"LoRA must be folded, but this call could not fold it (e.g. '{attention[0]}'; the reason is logged "
            "above). Set UNSLOTH_VLLM_MERGED_ROLLOUT=1 or unset it."
        )
pass


# lora_int_ids a caller passed explicitly at or above the automatic counter. vLLM's LoRA cache is keyed on the
# id, so an automatic request reusing one would be served the explicit request's (cached) weights.
_RESERVED_LORA_IDS = set()

def _reserve_lora_id(lora_request_id):
    # All Unsloth Zoo code licensed under LGPLv3
    if LORA_REQUEST_ID is not None and isinstance(lora_request_id, int) and lora_request_id >= LORA_REQUEST_ID:
        _RESERVED_LORA_IDS.add(lora_request_id)
pass

def _next_auto_lora_id():
    """The automatic counter, moved past any explicitly reserved id."""
    # All Unsloth Zoo code licensed under LGPLv3
    global LORA_REQUEST_ID
    if LORA_REQUEST_ID is None: LORA_REQUEST_ID = 1
    while LORA_REQUEST_ID in _RESERVED_LORA_IDS:
        _RESERVED_LORA_IDS.discard(LORA_REQUEST_ID)
        LORA_REQUEST_ID += 1
    return LORA_REQUEST_ID
pass


def _merged_rollout_lora_fallback(request, reason):
    # All Unsloth Zoo code licensed under LGPLv3
    global LORA_REQUEST_ID
    model = request.state.model_ref()
    if model is None:
        raise RuntimeError("Unsloth: the model behind this merged-rollout LoRA request was freed.")
    _MERGED_ROLLOUT_STATS["fallbacks"] += 1
    _merged_rollout_log_once(
        f"Unsloth: merged-weight rollout used vLLM LoRA (punica) for a call because {reason}."
    )
    with torch.inference_mode():
        return _build_lora_request(
            model, _merged_rollout_config_directory(request), True, _next_auto_lora_id(), reuse_gathered = True,
        )
pass


def _merged_rollout_config_directory(request):
    # Never the load_lora(path) folder: it may be read-only, and a rewrite changes the stamp the request is keyed on.
    # All Unsloth Zoo code licensed under LGPLv3
    global _SAVED_ADAPTER_CONFIG_DIRECTORY
    if not isinstance(request, _SavedAdapterMergedRequest): return request.save_directory
    if _SAVED_ADAPTER_CONFIG_DIRECTORY is None:
        import tempfile
        _SAVED_ADAPTER_CONFIG_DIRECTORY = tempfile.mkdtemp(prefix = "unsloth_saved_adapter_config_")
    return _SAVED_ADAPTER_CONFIG_DIRECTORY
pass


def _merged_rollout_rest_request(request, scope = None):
    """vLLM LoRA for the layers not folded (attention mode), or None when everything is folded."""
    # All Unsloth Zoo code licensed under LGPLv3
    global LORA_REQUEST_ID
    state = request.state
    if not state.rest: return None
    key = ("rest", id(state), request.save_directory)
    if scope is not None and key in scope.requests: return scope.requests[key]
    model = state.model_ref()
    if model is None:
        raise RuntimeError("Unsloth: the model behind this merged-rollout LoRA request was freed.")
    with torch.inference_mode():
        rest = _build_lora_request(model, _merged_rollout_config_directory(request), True, _next_auto_lora_id(),
                                   exclude = state.folded, reuse_gathered = True)
    if scope is not None: scope.requests[key] = rest
    return rest
pass


class _RolloutScope:
    """An open vllm_rollout_scope on one engine: the fold it holds and the vLLM LoRA requests it reuses."""
    # All Unsloth Zoo code licensed under LGPLv3
    __slots__ = ("depth", "hold", "state", "requests")

    def __init__(self):
        self.depth = 0
        self.hold = None      # ExitStack keeping merged_rollout(state) entered until the scope closes
        self.state = None     # the _MergedRolloutState that hold folded
        self.requests = {}    # LoRA requests built inside the scope, reused by every later call
pass


def _rollout_scope(llm):
    # All Unsloth Zoo code licensed under LGPLv3
    scope = getattr(llm, "_unsloth_rollout_scope", None) if llm is not None else None
    return scope if isinstance(scope, _RolloutScope) else None
pass


def _rollout_scope_idle_hold(scope):
    """The scope holds a fold and no call is running under it (chat -> generate nests a plain generate)."""
    # All Unsloth Zoo code licensed under LGPLv3
    return scope is not None and scope.hold is not None and scope.state.depth <= 1
pass


def _rollout_scope_release(llm, scope):
    """Restore the fold a scope holds, then drop the KV that the folded weights wrote under base hashes."""
    # All Unsloth Zoo code licensed under LGPLv3
    hold, scope.hold, scope.state = scope.hold, None, None
    if hold is None: return
    try:
        hold.close()
    finally:
        if not _reset_merged_rollout_prefix_cache(llm):
            llm._unsloth_merged_rollout_dirty = True
            _merged_rollout_log_once(
                "Unsloth: vLLM did not reset its prefix cache after a merged rollout. The base weights "
                "are restored; every later call resets it first and refuses to run if that fails."
            )
pass


def _rollout_scope_release_idle(llm, scope = None):
    """Before a call that must not read the fold a scope holds (a base-model, real-LoRA or LoRA-fallback call), restore
    it, then make sure the prefix cache no longer holds the KV the fold wrote under base hashes: a failed reset is
    retried and refuses the call if it fails again. True when a fold was released (the cache is then clean)."""
    # All Unsloth Zoo code licensed under LGPLv3
    if scope is None: scope = _rollout_scope(llm)
    if not _rollout_scope_idle_hold(scope): return False
    _rollout_scope_release(llm, scope)
    _merged_rollout_clean_cache(llm)
    return True
pass


@contextlib.contextmanager
def vllm_rollout_scope(llm):
    """Share one adapter fold and one vLLM LoRA request across every generate / chat call made inside, e.g. the
    turns of one tool-calling rollout, whose weights do not change between calls. Per call, a merged-weight rollout
    resets the prefix cache, folds, restores and resets again, and vLLM LoRA sends a new adapter name, so no turn
    can reuse the KV of the turns before it. Inside the scope the first call folds (or builds the request) and the
    restore plus reset run once at exit. Re-entrant. Nothing may run the training model or step the optimizer
    inside: its base weights hold the folded adapter until the scope closes."""
    # All Unsloth Zoo code licensed under LGPLv3
    if llm is None:
        yield
        return
    with _MERGED_ROLLOUT_LOCK:
        scope = _rollout_scope(llm)
        if scope is None:
            scope = _RolloutScope()
            llm._unsloth_rollout_scope = scope
        scope.depth += 1
    try:
        yield
    finally:
        with _MERGED_ROLLOUT_LOCK:
            scope.depth -= 1
            if scope.depth == 0:
                if _rollout_scope(llm) is scope: llm._unsloth_rollout_scope = None
                scope.requests.clear()
                _rollout_scope_release(llm, scope)
pass


def _merged_rollout_call(request, llm, call, cache_was_reset = False):
    # All Unsloth Zoo code licensed under LGPLv3
    state = request.state
    scope = _rollout_scope(llm)
    # Another adapter (or the LoRA fallback for another engine) must not run on top of the fold this scope holds.
    if scope is not None and scope.state is not state and _rollout_scope_release_idle(llm, scope):
        cache_was_reset = True
    if state.engine_ref() is not llm:
        # Folding here would change another engine's weights and sample this one's base.
        return call(_merged_rollout_lora_fallback(request, "the request was passed to a different vLLM engine"))
    if state.depth != 0:
        with merged_rollout(state): return call(_merged_rollout_rest_request(request, scope))
    model = state.model_ref()
    if state.poisoned is None and (model is None or not state.is_valid_for(model)):
        # Adapter or base changed while held: rebuild, never fold a stale P.
        fresh = prepare_merged_rollout(model) if model is not None else None
        if fresh is None:
            return call(_merged_rollout_lora_fallback(
                request, "the adapter or base weights changed and the model is no longer eligible"
            ))
        if fresh is not state:
            fresh_request = _MergedLoRARequest(fresh, _merged_rollout_config_directory(request))
            return _merged_rollout_call(fresh_request, llm, call, cache_was_reset)
    pass
    if not cache_was_reset and not _reset_merged_rollout_prefix_cache(llm):
        return call(_merged_rollout_lora_fallback(request, "vLLM did not reset its prefix cache before the fold"))
    llm._unsloth_merged_rollout_last = weakref.ref(state)
    rest_request = _merged_rollout_rest_request(request, scope)
    if scope is not None:
        # Fold once for the whole scope: its exit restores and resets the prefix cache.
        hold = contextlib.ExitStack()
        hold.enter_context(merged_rollout(state))
        scope.hold, scope.state = hold, state
        with merged_rollout(state): return call(rest_request)
    try:
        with merged_rollout(state): return call(rest_request)
    finally:
        if not _reset_merged_rollout_prefix_cache(llm):
            llm._unsloth_merged_rollout_dirty = True
            _merged_rollout_log_once(
                "Unsloth: vLLM did not reset its prefix cache after a merged rollout. The base weights "
                "are restored; every later call resets it first and refuses to run if that fails."
            )
    pass
pass


def _merged_rollout_has_sentinel(request):
    # All Unsloth Zoo code licensed under LGPLv3
    if isinstance(request, _MergedLoRARequest): return True
    return isinstance(request, (list, tuple)) and any(isinstance(x, _MergedLoRARequest) for x in request)
pass


def _merged_rollout_dispatch(request, llm, call, cache_was_reset):
    # All Unsloth Zoo code licensed under LGPLv3
    if isinstance(request, _MergedLoRARequest):
        return _merged_rollout_call(request, llm, call, cache_was_reset)
    if all(isinstance(x, _MergedLoRARequest) for x in request) and len({id(x.state) for x in request}) == 1:
        return _merged_rollout_call(request[0], llm, call, cache_was_reset)
    # No LoRA or base call may run on a scope's held fold; the adapter delta would apply twice.
    _rollout_scope_release_idle(llm)
    real = {}
    for x in request:
        if isinstance(x, _MergedLoRARequest) and id(x.state) not in real:
            real[id(x.state)] = _merged_rollout_lora_fallback(x, "a per-prompt lora_request list mixed requests")
    converted = [real[id(x.state)] if isinstance(x, _MergedLoRARequest) else x for x in request]
    return call(type(request)(converted))
pass


def _wrap_merged_rollout_call(bound, llm):
    # All Unsloth Zoo code licensed under LGPLv3
    @functools.wraps(bound)
    def unsloth_merged_rollout_call(*args, **kwargs):
        with _MERGED_ROLLOUT_LOCK:
            cache_was_reset = _merged_rollout_clean_cache(llm)
            args, kwargs = _saved_adapter_refresh_call(args, kwargs)
            request = kwargs.get("lora_request", None)
            position = None
            if not _merged_rollout_has_sentinel(request):
                position = next((i for i, x in enumerate(args) if _merged_rollout_has_sentinel(x)), None)
                if position is None:
                    # A base-model call inside a scope must not read the weights the scope holds folded.
                    _rollout_scope_release_idle(llm)
                    last = getattr(llm, "_unsloth_merged_rollout_last", lambda: None)()
                    if last is not None: _merged_rollout_wait_restore(last)
                    return bound(*args, **kwargs)
                request = args[position]
            def call(lora_request):
                if position is None: return bound(*args, **{**kwargs, "lora_request": lora_request})
                return bound(*args[:position], lora_request, *args[position + 1:], **kwargs)
            return _merged_rollout_dispatch(request, llm, call, cache_was_reset)
    pass
    return unsloth_merged_rollout_call
pass


def install_merged_rollout_engine_wrapper(llm):
    # All Unsloth Zoo code licensed under LGPLv3
    if llm is None or getattr(llm, "_unsloth_merged_rollout_wrapped", False): return llm
    # Not async engines: generate yields after returning, so the restore would precede inference.
    if any(
        inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn)
        for fn in (getattr(llm, name, None) for name in ("generate", "chat"))
    ):
        _merged_rollout_log_once("Unsloth: merged-weight rollouts need the synchronous vLLM LLM; using vLLM LoRA.")
        return llm
    wrapped = False
    for name in ("generate", "chat"):
        bound = getattr(llm, name, None)
        if bound is not None:
            setattr(llm, name, _wrap_merged_rollout_call(bound, llm))
            wrapped = True
    # LLMEngine (use_engine) has only request / step APIs: nothing to fold around, keep vLLM LoRA.
    if not wrapped:
        _merged_rollout_log_once("Unsloth: merged-weight rollouts need vLLM's LLM generate / chat; using vLLM LoRA.")
        return llm
    llm._unsloth_merged_rollout_wrapped = True
    return llm
pass


# load_lora(path) of a folder holding exactly the live adapter is served from the fold instead of vLLM LoRA.
# If the folder stamp or the adapter fingerprint changes before generate, the call falls back to a vLLM LoRA request.
_SAVED_ADAPTER_MATCH = {}
_SAVED_ADAPTER_CONFIG_DIRECTORY = None


class _SavedAdapterMergedRequest(_MergedLoRARequest):
    # All Unsloth Zoo code licensed under LGPLv3
    __slots__ = ("stamp", "versions", "lora_request_id", "path_request")

    def __init__(self, state, save_directory, stamp, versions, lora_request_id):
        super().__init__(state, save_directory)
        self.stamp = stamp
        self.versions = versions
        self.lora_request_id = lora_request_id
        self.path_request = None
    pass
pass


def _saved_adapter_stamp(save_directory):
    # All Unsloth Zoo code licensed under LGPLv3
    stamp = []
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        try:
            st = os.stat(os.path.join(save_directory, name))
        except (OSError, TypeError, ValueError):
            return None
        stamp.append((st.st_mtime_ns, st.st_size, st.st_ino))
    return tuple(stamp)
pass


def _live_lora_versions(model):
    # All Unsloth Zoo code licensed under LGPLv3
    params = tuple(
        (name, id(param), param.data_ptr(), param._version) for name, param in model.named_parameters()
        if _LORA_KEY_RE.search(name)
    )
    scalings = tuple(
        (name, tuple(module.scaling.items())) for name, module in model.named_modules()
        if (hasattr(module, "lora_A") or hasattr(module, "lora_embedding_A")) and isinstance(getattr(module, "scaling", None), dict)
    )
    return params, scalings
pass


def _saved_adapter_matches_live(model, save_directory):
    """save_lora casts to the model dtype, so live tensors are compared after the same cast."""
    # All Unsloth Zoo code licensed under LGPLv3
    def norm(value):
        return None if value in (None, False, {}, []) else value
    try:
        adapter = _lora_adapter_name(model)
        live_config = model.peft_config[adapter]
        saved_config = get_peft_config(save_directory)
        for field in ("r", "lora_alpha", "use_rslora", "use_dora", "rank_pattern", "alpha_pattern"):
            if norm(saved_config.get(field, None)) != norm(getattr(live_config, field, None)): return False
        # set_scale changes the scaling the fold reads without touching peft_config.
        for module in model.modules():
            scaling = getattr(module, "scaling", None)
            if not hasattr(module, "lora_A") or not isinstance(scaling, dict) or adapter not in scaling: continue
            r, alpha = module.r[adapter], module.lora_alpha[adapter]
            want = alpha / math.sqrt(r) if live_config.use_rslora else alpha / r
            if not math.isclose(scaling[adapter], want, rel_tol = 1e-9): return False
        saved = _saved_adapter_lora_tensors(save_directory)
        live = _strip_lora_adapter_name(_lora_state_dict(model), adapter)
        if len(saved) == 0 or set(saved) != set(live): return False
        for key, value in saved.items():
            weight = live[key]
            if weight.shape != value.shape: return False
            if not torch.equal(weight.detach().to(value.dtype), value.to(weight.device)): return False
        return True
    except Exception:
        return False
pass


def _saved_adapter_merged_request(model, save_directory, lora_request_id):
    # All Unsloth Zoo code licensed under LGPLv3
    if not isinstance(save_directory, (str, os.PathLike)) or not isinstance(model, torch.nn.Module): return None
    if not getattr(getattr(model, "vllm_engine", None), "_unsloth_merged_rollout_wrapped", False): return None
    if _lora_is_sharded(model): return None
    stamp = _saved_adapter_stamp(save_directory)
    if stamp is None: return None
    # Same refusal the path request gives for an adapter above the engine's max_lora_rank.
    _check_lora_rank_fits(model, save_directory)
    # Fold prepared only after the folder matches: another adapter's folder costs nothing.
    if not _merged_rollout_enabled(): return None
    versions = _live_lora_versions(model)
    key = os.path.abspath(save_directory)
    cached = _SAVED_ADAPTER_MATCH.get(key)
    if cached is not None and cached[0] == stamp and cached[1] == versions and cached[2]() is model:
        match = cached[3]
    else:
        with torch.inference_mode(False), torch.no_grad():
            match = _saved_adapter_matches_live(model, save_directory)
        _SAVED_ADAPTER_MATCH[key] = (stamp, versions, weakref.ref(model), match)
    if not match: return None
    state = prepare_merged_rollout(model)
    if state is None: return None
    return _SavedAdapterMergedRequest(state, save_directory, stamp, versions, lora_request_id)
pass


def _saved_adapter_refresh(request):
    # All Unsloth Zoo code licensed under LGPLv3
    if isinstance(request, (list, tuple)):
        if not any(isinstance(x, _SavedAdapterMergedRequest) for x in request): return request
        fresh = [_saved_adapter_refresh(x) for x in request]
        return request if all(a is b for a, b in zip(fresh, request)) else type(request)(fresh)
    if not isinstance(request, _SavedAdapterMergedRequest): return request
    if request.path_request is not None: return request.path_request
    model = request.state.model_ref()
    if model is not None and _saved_adapter_stamp(request.save_directory) == request.stamp \
        and _live_lora_versions(model) == request.versions:
        return request
    if model is None:
        raise RuntimeError("Unsloth: the model behind this LoRA request was freed.")
    with torch.inference_mode():
        request.path_request = _build_lora_request(model, request.save_directory, False, request.lora_request_id)
    return request.path_request
pass


def _saved_adapter_refresh_call(args, kwargs):
    # All Unsloth Zoo code licensed under LGPLv3
    if "lora_request" in kwargs:
        fresh = _saved_adapter_refresh(kwargs["lora_request"])
        if fresh is not kwargs["lora_request"]: kwargs = {**kwargs, "lora_request": fresh}
    for i, x in enumerate(args):
        if isinstance(x, (_SavedAdapterMergedRequest, list, tuple)):
            fresh = _saved_adapter_refresh(x)
            if fresh is not x: args = (*args[:i], fresh, *args[i + 1:])
    return args, kwargs
pass


@torch.inference_mode
def load_lora(model, save_directory, load_tensors = False, lora_request_id = None):

    # All Unsloth Zoo code licensed under LGPLv3
    global LORA_REQUEST_ID
    if LORA_REQUEST_ID is None: LORA_REQUEST_ID = 1

    if lora_request_id is None:
        lora_request_id = _next_auto_lora_id()
    else:
        _reserve_lora_id(lora_request_id)

    if not load_tensors:
        request = _saved_adapter_merged_request(model, save_directory, lora_request_id)
        if request is not None:
            LORA_REQUEST_ID += 1
            return request
    scope = _rollout_scope(getattr(model, "vllm_engine", None)) if load_tensors else None
    gathered = load_tensors and _fsdp2_merged_rollout_gather(model, scope)
    state = prepare_merged_rollout(model) if load_tensors else None
    if state is not None: return _MergedLoRARequest(state, save_directory)
    if scope is None: return _build_lora_request(model, save_directory, load_tensors, lora_request_id, reuse_gathered = gathered)
    # Same adapter for the whole scope: one name, so vLLM's prefix cache carries over between its calls.
    key = ("lora", id(model), save_directory)
    if key not in scope.requests:
        scope.requests[key] = _build_lora_request(
            model, save_directory, load_tensors, lora_request_id, reuse_gathered = gathered,
        )
    return scope.requests[key]
pass


def _fsdp2_merged_rollout_gather(model, scope = None):
    """Gather here, where every rank calls load_lora, so generate never gathers. Once per scope (ranks may run
    different turn counts); skipped where nothing folds. True when the gather is current."""
    # All Unsloth Zoo code licensed under LGPLv3
    if not (_fsdp2_merged_rollout_requested() and _merged_rollout_enabled()): return False
    if not getattr(getattr(model, "vllm_engine", None), "_unsloth_merged_rollout_wrapped", False): return False
    if _is_bitsandbytes_quantized(model) or \
        getattr(getattr(model, "config", None), "quantization_config", None) is not None:
        return False
    if not _lora_is_sharded(model): return False
    key = ("fsdp2_gather", id(model))
    if scope is not None and key in scope.requests: return True
    with torch.inference_mode(False):
        _lora_state_dict(model)
    if scope is not None: scope.requests[key] = True
    return True
pass


def _lora_tensors_for_vllm(model, reuse_gathered = False):
    """_lora_state_dict with stacked expert LoRA as views of one clone per stack (vLLM only reads them)."""
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        from unsloth_zoo.temporary_patches.moe_grouped_modulelist import packed_stacked_state_dict
    except Exception:
        packed_stacked_state_dict = contextlib.nullcontext
    with packed_stacked_state_dict():
        return _expert_parallel_full_lora(model, _lora_state_dict(model, reuse_gathered))
pass


def _build_lora_request(model, save_directory, load_tensors, lora_request_id, exclude = None, reuse_gathered = False):
    # All Unsloth Zoo code licensed under LGPLv3
    global LORA_REQUEST_ID
    if not load_tensors and not os.path.exists(save_directory):
        raise OSError(f"Unsloth: LoRA filepath = {save_directory} does not exist!")

    from vllm.lora.request import LoRARequest
    if load_tensors:
        peft_config = _live_lora_config(model, save_directory)
        state_dict = _strip_lora_adapter_name(_lora_tensors_for_vllm(model, reuse_gathered), _lora_adapter_name(model))
        if exclude:
            # Folded into the base weights already: sending them too would apply the delta twice.
            state_dict = {k: v for k, v in state_dict.items() if _LORA_KEY_RE.split(k)[0] not in exclude}
            if len(state_dict) == 0: return None
        if getattr(getattr(model, "vllm_engine", None), "_unsloth_lora_without_attention", False):
            _merged_rollout_require_attention_folded(state_dict)

        state_dict = _remap_moe_expert_lora_keys(model, state_dict)
        _check_lora_is_servable(model, list(state_dict), "the training model", peft_config)
        state_dict = _pad_lone_moe_expert_lora(model, state_dict)

        lora_request = LoRARequest(str(lora_request_id), lora_request_id, lora_tensors = state_dict, lora_config = peft_config)
    else:
        _check_lora_rank_fits(model, save_directory)
        # Same checks on the path branch, read off the checkpoint header.
        _saved_keys = _saved_adapter_lora_keys(save_directory)
        _saved_peft_config = None
        if len(_saved_keys) != 0:
            try:
                _saved_peft_config = get_peft_config(save_directory)
            except Exception:
                _saved_peft_config = None
        # Path loading skips the expert rename and lone-pair padding: pass tensors when either applies.
        _remapped_keys = list(_remap_moe_expert_lora_keys(model, dict.fromkeys(_saved_keys)))
        _lone_expert_pairs = len(_moe_lone_expert_lora_prefixes(_remapped_keys)) != 0
        if _saved_peft_config is not None and (_remapped_keys != _saved_keys or _lone_expert_pairs):
            state_dict = _remap_moe_expert_lora_keys(model, _saved_adapter_lora_tensors(save_directory))
            _check_lora_is_servable(model, list(state_dict), save_directory, _saved_peft_config)
            state_dict = _pad_lone_moe_expert_lora(model, state_dict)
            lora_request = LoRARequest(
                str(lora_request_id), lora_request_id,
                lora_tensors = state_dict, lora_config = _saved_peft_config,
            )
        else:
            if len(_saved_keys) != 0:
                _check_lora_is_servable(model, _saved_keys, save_directory, _saved_peft_config)
            lora_request = LoRARequest(str(lora_request_id), lora_request_id, save_directory)
    pass

    LORA_REQUEST_ID += 1
    return lora_request
pass


def generate_batches(llm, inputs, n_batches = None, lora_request = None, *args, **kwargs):
    # All Unsloth Zoo code licensed under LGPLv3
    # Split into batches; a single llm.generate would OOM
    if n_batches is None:
        if "UNSLOTH_VLLM_BATCHES" in os.environ:
            n_batches = int(os.environ["UNSLOTH_VLLM_BATCHES"])
        elif getattr(llm, "_unsloth_batches", None) is not None:
            n_batches = llm._unsloth_batches
        else:
            free_memory, total_memory = get_mem_info()
            total_memory_gb = round(total_memory / 1024 / 1024 / 1024, 2)
            if   total_memory_gb <=  8: n_batches = llm.approx_max_num_seqs // 10
            elif total_memory_gb <= 16: n_batches = llm.approx_max_num_seqs // 5
            elif total_memory_gb <= 24: n_batches = llm.approx_max_num_seqs // 2
            else: n_batches = llm.approx_max_num_seqs
            # Small engines round to 0; keep the width on the engine, not the environment.
            n_batches = max(n_batches, 1)
            try: llm._unsloth_batches = n_batches
            except Exception: pass

            if n_batches != llm.approx_max_num_seqs:
                print(f"Unsloth: Will use {n_batches} batches to reduce memory usage for generation!")
        pass
    pass

    # Fallback to llm.vllm_lora_request is disabled for now: it might interfere with the reference model in RL.

    batches = create_batches(inputs, n_batches)
    tp_group = _vllm_tp_group() if getattr(llm, "_unsloth_tensor_parallel", None) is not None else None
    if tp_group is not None:
        # Every generate on a tensor parallel engine is a tp-group collective: equal call counts per rank.
        import torch.distributed as dist
        batches += [[]] * (_all_reduce_int(len(batches), dist.ReduceOp.MAX, group = tp_group.cpu_group) - len(batches))
    if getattr(llm, "_unsloth_expert_parallel", None) is not None:
        # Expert parallel engines step together: a rank out of batches still joins (empty) generate calls.
        import torch.distributed as dist
        batches += [[]] * (_all_reduce_int(len(batches), dist.ReduceOp.MAX) - len(batches))
        select_lora = getattr(llm, "_unsloth_ep_select_lora", None)
        if select_lora is not None: select_lora(lora_request)
    kwargs["lora_request"] = lora_request
    output_list = []
    for batch in batches:
        outputs = llm.generate(batch, *args, **kwargs)
        output_list += list(outputs)
    pass
    return output_list
pass


def delete_vllm(llm = None):
    # Hand flashinfer back to the session first: the teardown below can raise, and the caller should not be left with a hidden module.
    global _UNSLOTH_FLASHINFER_UNUSABLE, _UNSLOTH_FLASHINFER_BLOCK_OWNERS
    if _UNSLOTH_FLASHINFER_BLOCK_OWNERS > 0:
        _UNSLOTH_FLASHINFER_BLOCK_OWNERS -= 1
    if _UNSLOTH_FLASHINFER_BLOCK_OWNERS == 0:
        _unblock_flashinfer_import()
        _UNSLOTH_FLASHINFER_UNUSABLE = False
    # From https://github.com/vllm-project/vllm/issues/1908
    from vllm.distributed.parallel_state import (
        destroy_model_parallel,
        destroy_distributed_environment,
    )
    destroy_model_parallel()
    destroy_distributed_environment()
    if llm is not None:
        del llm.llm_engine.model_executor
        del llm
        llm = None
    with contextlib.suppress(AssertionError):
        torch.distributed.destroy_process_group()
    gc.collect()
    _device_empty_cache()
    try:
        import ray
        ray.shutdown()
    except:
        pass
    return llm
pass


def _test_same_model(model, new_model, input_ids):
    # All Unsloth Zoo code licensed under LGPLv3
    from transformers.models.llama.modeling_llama import (
        apply_rotary_pos_emb,
        ALL_ATTENTION_FUNCTIONS,
    )
    from peft.utils.integrations import dequantize_module_weight as df

    A =     model.model.embed_tokens(input_ids)
    B = new_model.model.embed_tokens(input_ids)
    torch.testing.assert_close(model.model.embed_tokens.weight, new_model.model.embed_tokens.weight)
    torch.testing.assert_close(A, B)

    position_ids = torch.arange(input_ids.shape[1], device = "cuda")
    position_ids = position_ids.repeat((1, input_ids.shape[0]))
    rotary_A =     model.model.rotary_emb(A, position_ids)
    new_rotary = new_model.model.rotary_emb.__class__(new_model.config, device = "cuda")
    rotary_B = new_rotary(B, position_ids)
    torch.testing.assert_close(rotary_A[0], rotary_B[0])
    torch.testing.assert_close(rotary_A[1], rotary_B[1])

    for i, (old, new) in enumerate(zip(model.model.layers, new_model.model.layers)):
        print(i, end = ",")
        residualA = A
        residualB = B

        torch.testing.assert_close(old.input_layernorm.weight, new.input_layernorm.weight)
        A = old.input_layernorm(A)
        B = new.input_layernorm(B)

        AA, _ = old.self_attn(A.clone(), attention_mask = None, position_embeddings = rotary_A)
        BB, _ = new.self_attn(B.clone(), attention_mask = None, position_embeddings = rotary_B)
        torch.testing.assert_close(AA, BB, rtol = 0.01, atol = 0.005)

        torch.testing.assert_close(df(old.self_attn.q_proj), df(new.self_attn.q_proj))
        torch.testing.assert_close(df(old.self_attn.k_proj), df(new.self_attn.k_proj))
        torch.testing.assert_close(df(old.self_attn.v_proj), df(new.self_attn.v_proj))

        input_shapeA = A.shape[:-1]
        hidden_shapeA = (*input_shapeA, -1, old.self_attn.head_dim)
        QA = old.self_attn.q_proj(A).view(hidden_shapeA).transpose(1, 2)
        KA = old.self_attn.k_proj(A).view(hidden_shapeA).transpose(1, 2)
        VA = old.self_attn.v_proj(A).view(hidden_shapeA).transpose(1, 2)

        input_shapeB = B.shape[:-1]
        hidden_shapeB = (*input_shapeB, -1, new.self_attn.head_dim)
        QB = new.self_attn.q_proj(B).view(hidden_shapeB).transpose(1, 2)
        KB = new.self_attn.k_proj(B).view(hidden_shapeB).transpose(1, 2)
        VB = new.self_attn.v_proj(B).view(hidden_shapeB).transpose(1, 2)
        torch.testing.assert_close(QA, QB, rtol = 0.01, atol = 0.005)
        torch.testing.assert_close(KA, KB, rtol = 0.01, atol = 0.005)
        torch.testing.assert_close(VA, VB, rtol = 0.01, atol = 0.005)

        QA, KA = apply_rotary_pos_emb(QA, KA, *rotary_A)
        QB, KB = apply_rotary_pos_emb(QB, KB, *rotary_B)
        torch.testing.assert_close(QA, QB, rtol = 0.01, atol = 0.005)
        torch.testing.assert_close(KA, KB, rtol = 0.01, atol = 0.005)

        f = ALL_ATTENTION_FUNCTIONS[old.self_attn.config._attn_implementation]
        attentionA, _ = f(old.self_attn, QA, KA, VA,
            attention_mask = None,
            dropout = 0.0 if not old.self_attn.training else old.self_attn.attention_dropout,
            scaling = old.self_attn.scaling,
        )
        f = ALL_ATTENTION_FUNCTIONS[new.self_attn.config._attn_implementation]
        attentionB, _ = f(new.self_attn, QB, KB, VB,
            attention_mask = None,
            dropout = 0.0 if not new.self_attn.training else new.self_attn.attention_dropout,
            scaling = new.self_attn.scaling,
        )
        torch.testing.assert_close(attentionA, attentionB)

        A = attentionA.reshape(*input_shapeA, -1).contiguous()
        A = old.self_attn.o_proj(A)
        B = attentionB.reshape(*input_shapeB, -1).contiguous()
        B = new.self_attn.o_proj(B)
        torch.testing.assert_close(A, B, rtol = 0.01, atol = 0.005)
        torch.testing.assert_close(AA, BB, rtol = 0.01, atol = 0.005)
        torch.testing.assert_close(AA, B, rtol = 0.01, atol = 0.005)
        torch.testing.assert_close(BB, B, rtol = 0.01, atol = 0.005)

        residualA = A
        residualB = B
        torch.testing.assert_close(old.post_attention_layernorm.weight, new.post_attention_layernorm.weight)
        A = old.post_attention_layernorm(A)
        B = new.post_attention_layernorm(B)
        torch.testing.assert_close(A, B, rtol = 0.01, atol = 0.005)

        AA = old.mlp(A.clone())
        BB = new.mlp(B.clone())
        torch.testing.assert_close(AA, BB, rtol = 0.01, atol = 0.005)
        gateA = old.mlp.gate_proj(A)
        gateB = new.mlp.gate_proj(B)
        torch.testing.assert_close(gateA, gateB, rtol = 0.01, atol = 0.005)
        upA = old.mlp.up_proj(A)
        upB = new.mlp.up_proj(B)
        torch.testing.assert_close(upA, upB, rtol = 0.01, atol = 0.005)
        A = old.mlp.act_fn(gateA) * upA
        B = new.mlp.act_fn(gateB) * upB
        A = old.mlp.down_proj(A)
        B = new.mlp.down_proj(B)
        torch.testing.assert_close(A, B, rtol = 0.01, atol = 0.005)
        torch.testing.assert_close(AA, BB, rtol = 0.01, atol = 0.005)
        torch.testing.assert_close(AA, A, rtol = 0.01, atol = 0.005)
        torch.testing.assert_close(BB, B, rtol = 0.01, atol = 0.005)

        A = residualA + A
        B = residualB + B
        torch.testing.assert_close(A, B, rtol = 0.01, atol = 0.005)

        B = A.clone()
    pass

    A =     model.model.norm(A)
    B = new_model.model.norm(B)
    torch.testing.assert_close(A, B)

    # LM Head testing
    try:
        if hasattr(model, 'lm_head') and hasattr(new_model, 'lm_head'):
            if model.lm_head.weight is not None and new_model.lm_head.weight is not None:
                torch.testing.assert_close(model.lm_head.weight, new_model.lm_head.weight)

        if hasattr(model, 'lm_head') and hasattr(new_model, 'lm_head'):
            A = model.lm_head(A)
            B = new_model.lm_head(B)
            torch.testing.assert_close(A, B)
    except Exception as e:
        print(f"Unsloth: lm_head test failed. Error: {e}")

    return
pass

def _get_dense_causal_lm_state_dict(model):
    state_dict = model.state_dict()
    if not any(key.startswith("model.language_model.") for key in state_dict):
        return state_dict, False

    normalized = {}
    prefix = "model.language_model."
    for key, value in state_dict.items():
        if key.startswith(prefix):
            normalized["model." + key[len(prefix):]] = value
        elif key.startswith("lm_head."):
            normalized[key] = value
    return normalized, True
pass

def _test_whole_model_forward(model, new_model, input_ids):
    kwargs = dict(
        input_ids = input_ids,
        labels = input_ids,
        output_hidden_states = True,
        use_cache = False,
    )
    old_outputs = model(**kwargs)
    new_outputs = new_model(**kwargs)
    torch.testing.assert_close(old_outputs.logits, new_outputs.logits)
    if getattr(old_outputs, "loss", None) is not None and getattr(new_outputs, "loss", None) is not None:
        torch.testing.assert_close(old_outputs.loss, new_outputs.loss)
    if getattr(old_outputs, "hidden_states", None) is not None and getattr(new_outputs, "hidden_states", None) is not None:
        for old_hidden, new_hidden in zip(old_outputs.hidden_states, new_outputs.hidden_states):
            torch.testing.assert_close(old_hidden, new_hidden, rtol = 1e-3, atol = 1e-4)
pass

@torch.inference_mode()
def test_model_conversion(original_model, new_model):
    """Simplified model conversion test (replaces _test_same_model)."""
    print("=== MODEL CONVERSION TEST ===")

    # Compare attributes; missing ones don't raise.
    compare_attributes(original_model, new_model)

    try:
        assert_same_state_dict(original_model.state_dict(), new_model.state_dict())
        print("✅ State dict comparison passed!")
    except Exception as e:
        print(f"❌ State dict comparison failed: {e}")
        return False

    print("✅ Model conversion test completed!")
    return True

def _test_is_same_vlm(model, new_model, processor, test_backward=False):
    # All Unsloth Zoo code licensed under LGPLv3
    assert model.device == new_model.device
    assert model.dtype == new_model.dtype

    messages = [{
        "role" : "user",
        "content": [
            { "type": "image", "image": "https://files.worldwildlife.org/wwfcmsprod/images/Sloth_Sitting_iStock_3_12_2014/story_full_width/8l7pbjmj29_iStock_000011145477Large_mini__1_.jpg"},
            { "type": "text",  "text" : "Which films does this animal feature in?" }
        ]
    }]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    if processor.__class__.__name__ in ("Gemma3Processor", "Gemma4Processor"):
        try:
            from transformers.image_utils import load_image
            image = load_image(messages[0]["content"][0]["image"])
        except Exception:
            from PIL import Image
            image = Image.new("RGB", (224, 224), color = (128, 128, 128))
        inputs = processor(
            text = [text],
            images = [image],
            return_tensors = "pt",
        )
    else:
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        )
    inputs = inputs.to(model.device)
    for _k, _v in list(inputs.items()):
        if torch.is_tensor(_v) and torch.is_floating_point(_v):
            inputs[_k] = _v.to(dtype = model.dtype)

    with torch.no_grad():
        original_outputs = model(**inputs)
        new_outputs = new_model(**inputs)
        torch.testing.assert_close(original_outputs.logits, new_outputs.logits)
        print(f'Forward pass logits match!')

    inputs['labels'] = inputs['input_ids']
    original_outputs = model(**inputs)
    new_outputs = new_model(**inputs)
    torch.testing.assert_close(original_outputs.loss, new_outputs.loss)
    print('Losses match !')

    if test_backward:
        original_model_stats = {
            'pre': defaultdict(list),
            'post': defaultdict(list),
            'backward': defaultdict(list)
        }

        new_model_stats = {
            'pre': defaultdict(list),
            'post': defaultdict(list),
            'backward': defaultdict(list)
        }

        register_hooks(model, original_model_stats)
        register_hooks(new_model, new_model_stats)

        from copy import deepcopy
        inputs['labels'] = deepcopy(inputs['input_ids'])
        inputs['input_ids'].requires_grad = True

        original_outputs = model(**inputs)
        new_outputs = new_model(**inputs)

        torch.testing.assert_close(original_outputs.loss, new_outputs.loss)
        print('Losses match!')

        original_outputs.loss.backward()
        new_outputs.loss.backward()

        matches = []
        mismatches = []
        for layer_name in original_model_stats['backward'].keys():
            original_grads = torch.tensor(original_model_stats['backward'][layer_name])
            new_grads = torch.tensor(new_model_stats['backward'][layer_name])
            try:
                torch.testing.assert_close(original_grads, new_grads, atol=1e-6)
                matches.append(layer_name)
            except Exception as e:
                print(f"Gradient mismatch in layer '{layer_name}': {e}")
                mismatches.append(layer_name)
        print(f"Backward gradient statistics match for {len(matches)} layers: {matches}")
        print(f"Backward gradient statistics mismatch for {len(mismatches)} layers: {mismatches}")
pass


def _read_unsloth_vision_source() -> str:
    _VISION_TAIL = ("unsloth", "models", "vision.py")
    from importlib.metadata import files, PackageNotFoundError, PackagePath
    from pathlib import Path
    # 1) Via installed distribution metadata (no import of the package)
    try:
        for entry in files("unsloth") or ():
            if isinstance(entry, PackagePath):
                parts = entry.parts
                if len(parts) >= 3 and tuple(parts[-3:]) == _VISION_TAIL:
                    return entry.read_text(encoding = "utf-8")
    except PackageNotFoundError:
        pass

    # 2) Fallback: scan sys.path for a plain file
    for base in map(Path, sys.path):
        candidate = base.joinpath(*_VISION_TAIL)
        if candidate.is_file():
            return candidate.read_text(encoding = "utf-8")
    raise FileNotFoundError("Could not locate unsloth/models/vision.py without importing it")
pass


def get_vllm_supported_vlm(_VAR_NAME = "VLLM_SUPPORTED_VLM"):
    """Parse VLLM_SUPPORTED_VLM from unsloth/models/vision.py as a literal."""
    src = _read_unsloth_vision_source()
    tree = ast.parse(src)

    # Support: `VLLM_SUPPORTED_VLM = [...]` and `VLLM_SUPPORTED_VLM: list[str] = [...]`
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(getattr(t, "id", None) == _VAR_NAME for t in node.targets):
                return ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign):
            if getattr(node.target, "id", None) == _VAR_NAME:
                return ast.literal_eval(node.value)
    raise ValueError(f"{_VAR_NAME} not found as a literal in unsloth/models/vision.py")
pass


@torch.inference_mode
def _test_get_vllm_state_dict(
    model_name = "unsloth/Llama-3.2-3B-Instruct-unsloth-bnb-4bit",
    dtype = torch.float16,
    gpu_memory_utilization = 0.7,
    counts = 100,
    conservativeness = 1.0,
    float8_kv_cache = False,
    unsloth_vllm_standby = False,
    load_in_4bit = False,
    skip_generation = False,
    is_vision_model = False,
    compilation_config = None,
):
    # All Unsloth Zoo code licensed under LGPLv3
    # Check if model is allowed to be used in vLLM
    gc.collect()
    _device_empty_cache()

    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(
        model_name,
        token = None,
        revision = None,
        trust_remote_code = False,
        attn_implementation = "sdpa",
    )
    config.model_name = model_name

    if not vllm_dynamic_quant_supported(model_name, config):
        raise NotImplementedError(f"Unsloth: Dynamic quant of {model_name} not supported in vLLM")

    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    bnb_config = None
    load_in_4bit = model_name.lower().endswith("-bnb-4bit") or load_in_4bit
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit              = True,
            bnb_4bit_use_double_quant = True,
            bnb_4bit_quant_type       = "nf4",
            bnb_4bit_compute_dtype    = dtype,
        )
    pass
    kwargs = dict()
    if load_in_4bit: kwargs["quantization_config"] = bnb_config
    kwargs = add_dtype_kwargs(dtype, kwargs)
    # Must patch BnB compute_dtype since it's forced to bfloat16!
    patch_bitsandbytes_quant_state()
    # patch_bitsandbytes_compute_dtype(dtype)
    model_type = getattr(config, "model_type", "causal_lm")

    enable_lora = model_type not in ("mllama", "gemma4")
    if compilation_config is None and model_type == "gemma4":
        compilation_config = 0

    if not is_vision_model:
        model_class = AutoModelForCausalLM
    else:
        VLLM_SUPPORTED_VLM = get_vllm_supported_vlm()
        if model_type in VLLM_SUPPORTED_VLM:
            import transformers
            from .empty_model import _is_known_architecture
            # `model_type` and `architectures` are independent fields of the same
            # downloaded config.json, so the check above constrains neither this
            # `getattr` nor the `from_pretrained` call below it: a config declaring a
            # supported model_type and `architectures: ["AutoTokenizer"]` resolves and
            # invokes an unrelated transformers class. Same gate as create_empty_vision_model.
            architecture = config.architectures[0]
            if not _is_known_architecture(architecture):
                raise ValueError(
                    f"Unsloth: config.json declares architecture `{architecture}`, which "
                    f"is not a model architecture transformers registers."
                )
            model_class = getattr(transformers, architecture)
        else:
            raise ValueError(f"Unsloth: Model type {model_type} not supported for vision models")

    print(f'Loading model with type {model_class}')
    model = model_class.from_pretrained(
        model_name,
        device_map          = "sequential",
        # torch_dtype         = dtype,  transformers moved torch_dtype to dtype
        attn_implementation = "sdpa",
        low_cpu_mem_usage   = True,
        **kwargs,
    )

    # unpatch_bitsandbytes_compute_dtype()
    for param in model.parameters():
        param.requires_grad_(False)
    model, _ = patch_model_and_tokenizer(model, None)
    model.eval()
    if not is_vision_model and _is_gemma4_config(model.config):
        extraction_config = getattr(model.config, "text_config", model.config)
    else:
        extraction_config = model.config if not is_vision_model else config
    extraction_config.model_name = model_name
    dense_state_dict, text_normalized_state_dict = _get_dense_causal_lm_state_dict(model)

    # Disable vLLM multiprocessing for state dict extraction
    patch_vllm()

    llm = load_vllm(
        model_name             = model_name,
        config                 = config,
        gpu_memory_utilization = gpu_memory_utilization,
        dtype                  = dtype,
        conservativeness       = conservativeness,
        float8_kv_cache        = float8_kv_cache,
        unsloth_vllm_standby   = unsloth_vllm_standby,
        use_bitsandbytes       = load_in_4bit,
        is_vision_model        = is_vision_model,
        enable_lora            = enable_lora,
        compilation_config     = compilation_config,
    )

    state_dict, quant_state_dict = get_vllm_state_dict(
        llm,
        return_state_dict = True,
        config = extraction_config,
        is_vision_model = is_vision_model,
    )

    assert_same_state_dict(dense_state_dict, state_dict)

    new_model = convert_vllm_to_huggingface(quant_state_dict, extraction_config, dtype, is_vision_model = is_vision_model)
    if text_normalized_state_dict:
        assert_same_state_dict(dense_state_dict, new_model.state_dict())
    else:
        test_model_conversion(model, new_model)
    new_model, _ = patch_model_and_tokenizer(new_model, None)
    new_model.eval()

    # Run the model as well
    if not is_vision_model:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        messages = [
            [{"role": "user", "content": "Continue the fibonnaci sequence: 1, 1, 2, 3, 5, 8,"},],
            [{"role": "user", "content": "Write a long poem about the world."},],
            [{"role": "user", "content": "What is the capital of France? Describe it."},],
            [{"role": "user", "content": "Why is the sky blue?"},],
            [{"role": "user", "content": "Explain Newton's third law of motion."},],
            [{"role": "user", "content": "Why is spacetime bent?"},],
            [{"role": "user", "content": "Explain heliocentricism."},],
            [{"role": "user", "content": "Derive the formula for an infinite sum of 1, 1/2, 1/4, 1/8 and so on."},],
        ]*counts
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize = False,
            add_generation_prompt = True, # Must add for generation
            padding = True,
        )

        from vllm import SamplingParams
        sampling_params = SamplingParams(
            # temperature = 1.5,
            # min_p = 0.1,
            temperature = 0.8,
            top_p = 0.95,
            logprobs = 0,
            prompt_logprobs = 0,
            max_tokens = 256,
        )

        if not skip_generation:
            # Split into batches to avoid OOM
            batches = create_batches(inputs, llm.approx_max_num_seqs)
            completion_ids = []
            for batch in batches:
                outputs = llm.generate(batch, sampling_params)
                completion_ids.extend(out.token_ids for completions in outputs for out in completions.outputs)
            pass
            del completion_ids

        # Check all hidden states manually
        input_ids = tokenizer(inputs[0], add_special_tokens = False, return_tensors = "pt")
        input_ids = input_ids["input_ids"].to("cuda", non_blocking = True)
        model_layers = getattr(getattr(model, "model", None), "layers", ())
        supports_layerwise_test = (
            not text_normalized_state_dict
            and len(model_layers) != 0
            and all(hasattr(layer, "self_attn") for layer in model_layers)
            and hasattr(getattr(model, "model", None), "rotary_emb")
        )
        if supports_layerwise_test:
            _test_same_model(model, new_model, input_ids)
        else:
            _test_whole_model_forward(model, new_model, input_ids)
    else:
        # VLMs lack a standard forward path; test whole-model forward only.
        # TODO: maybe add layer-wise checks.
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(model_name)
        _test_is_same_vlm(model, new_model, processor, False)

    delete_vllm(llm)

    # Delete model as well
    try:
        model.model.embed_tokens.weight = None
        new_model.model.embed_tokens.weight = None

        for i in range(len(model.model.layers)):
            model.model.layers[i] = None
            new_model.model.layers[i] = None
        pass

        model.model.norm.weight = None
        new_model.model.norm.weight = None
        model.lm_head.weight = None
        new_model.lm_head.weight = None
        model.model = None
        new_model.model = None
    except:
        pass

    del model
    del new_model
    print(f'Test passed!')
    collect_garbage(after = _device_empty_cache)
pass


def test_get_vllm_state_dict():
    # All Unsloth Zoo code licensed under LGPLv3
    patch_vllm()

    free_memory, total_memory = get_mem_info()

    model_names = [
        ("unsloth/Llama-3.2-1B-Instruct-bnb-4bit", 100,),
        ("unsloth/Llama-3.2-1B-Instruct-unsloth-bnb-4bit", 100,),
        ("unsloth/Llama-3.2-3B-Instruct-unsloth-bnb-4bit", 50,),
    ]
    bfloat16_dtype = torch.float16
    if total_memory >= 40 * 1000 * 1000 * 1000:
        model_names += [
            ("unsloth/Qwen2.5-3B-Instruct", 50,),
            ("unsloth/Llama-3.2-1B-Instruct-bnb-4bit", 100,),
            ("unsloth/meta-Llama-3.1-8B-Instruct-unsloth-bnb-4bit", 25,),
            ("unsloth/Qwen2.5-7B-Instruct-bnb-4bit", 25,),
        ]
        bfloat16_dtype = torch.bfloat16
    pass

    for i, (model_name, counts,) in enumerate(model_names):
        gc.collect()
        _device_empty_cache()
        dtype = torch.float16 if i % 2 == 0 else bfloat16_dtype
        print(f"##### Testing {model_name} with dtype = {dtype} #####")
        if bfloat16_dtype == torch.float16:
            counts = counts // 4
            conservativeness = 0.8
            float8_kv_cache = True
            gpu_memory_utilization = 0.5
        else:
            conservativeness = 1.0
            float8_kv_cache = True
            gpu_memory_utilization = 0.7
        try:
            _test_get_vllm_state_dict(
                model_name = model_name,
                dtype = dtype,
                gpu_memory_utilization = gpu_memory_utilization,
                counts = counts,
                conservativeness = conservativeness,
                float8_kv_cache = float8_kv_cache,
                unsloth_vllm_standby = unsloth_vllm_standby,
            )
        except Exception as error:
            error = str(error)
            raise RuntimeError(f"[{model_name}]\n{error}")
        gc.collect()
        _device_empty_cache()
