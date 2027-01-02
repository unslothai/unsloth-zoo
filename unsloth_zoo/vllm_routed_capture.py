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

"""Routed experts of a whole vLLM rollout in one log: nothing per request and step on the CPU, one copy at the end.

vLLM's own capture hands each request its rows after every decode step. Training reads them after the rollout, so
the in-process engine only appends a step's rows to a small GPU log here. The log goes to the CPU when it is full
and when generate returns, and is sorted by request there. A vLLM whose interface is not known keeps its own capture.
"""

__all__ = [
    "CapturedRoutes",
    "attach_routes",
    "install_rollout_capture",
    "rollout_capture_of",
]

import inspect
import os
import warnings

import numpy as np
import torch

ROLLOUT_CAPTURE_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY_CAPTURE"
# Rows of the GPU log (at least one full step): 1.5 KB per row for 32 layers with 8 experts per token.
_LOG_ROWS = 4096
# What vLLM 0.35 - 0.36 call on the two connectors; an engine that needs more keeps vLLM's classes.
_SCHEDULER_METHODS = {
    "build_connector_meta", "max_cache_hit", "cap_external_hit", "request_loading", "take_output",
    "request_finished", "objects_dropped", "loads_failed",
}
_WORKER_METHODS = {
    "initialize_output_storage", "_owns_output", "_track_output", "process_output", "_apply_metadata",
    "_close_output_storage",
}
_ACTIVE = None


class CapturedRoutes:
    """ids int16 and fp32 weights [tokens, layers, top k] of one sequence; id -1: vLLM did not compute that token."""

    def __init__(self, ids, weights):
        self.ids = ids
        self.weights = weights


class _RolloutCapture:
    """vLLM's worker connector and capturer in one."""

    def __init__(self, model, vllm_config, shape, bind):
        layers, _, top_k = shape
        steps = int(vllm_config.scheduler_config.max_num_batched_tokens)
        rows = max(_LOG_ROWS, steps)
        device = next(model.parameters()).device
        # Written inside vLLM's CUDA graphs, so these two keep their addresses for the engine's lifetime.
        # Dense layers never write: -1 is "no route".
        self.step_ids = torch.full((layers, steps, top_k), -1, dtype = torch.int16, device = device)
        self.step_weights = torch.zeros((layers, steps, top_k), dtype = torch.float32, device = device)
        self.log_ids = torch.zeros((rows, layers, top_k), dtype = torch.int16, device = device)
        self.log_weights = torch.zeros((rows, layers, top_k), dtype = torch.float32, device = device)
        self.restore_rows = None
        self.start()
        bind(model, self)
        if self.restore_rows is not None:
            raise ValueError("this model reorders its rows before the capture")

    def start(self):
        self.used = 0
        self.chunks = []
        self.steps = []
        # vLLM's request id -> number, in the order of their first outputs.
        self.numbers = {}
        self.recording = False

    # Called by the routers, inside the CUDA graph.
    def capture(self, layer_id, topk_ids, topk_weights = None):
        n = topk_ids.shape[0]
        self.step_ids[layer_id, :n] = topk_ids
        if topk_weights is None:
            # Ids only (a kernel that routes by itself): all zero weights mean none.
            self.step_weights[layer_id, :n] = 0
        else:
            self.step_weights[layer_id, :n] = topk_weights

    # vLLM's worker connector interface.
    def initialize_output_storage(self, *args, **kwargs):
        pass

    def begin_step(self, *args, **kwargs):
        pass

    def take_dropped_objects(self):
        return None

    def close(self):
        self.start()

    def prepare_output(self, input_batch, *args, **kwargs):
        if not self.recording:
            return None
        request_ids = input_batch.req_ids
        bounds = np.array(input_batch.query_start_loc_np[: len(request_ids) + 1])
        n = int(bounds[-1])
        if self.used + n > self.log_ids.shape[0]:
            self._flush()
        rows = slice(self.used, self.used + n)
        self.log_ids[rows] = self.step_ids[:, :n].transpose(0, 1)
        self.log_weights[rows] = self.step_weights[:, :n].transpose(0, 1)
        self.used += n
        if self.steps and self.steps[-1][0] == request_ids:
            request_ids = self.steps[-1][0]
        else:
            request_ids = list(request_ids)
        self.steps.append((request_ids, np.array(input_batch.num_computed_tokens_np[: len(request_ids)]), bounds))
        # No pending output: vLLM then has nothing to copy, split and carry for the requests of this step.
        return None

    @torch.inference_mode()  # the buffers were made inside vLLM's, and generate's wrapper calls this outside it
    def _flush(self):
        if self.used:
            ids, weights = self.log_ids[: self.used], self.log_weights[: self.used]
            # Checked here, where it costs the GPU microseconds: a real top-k picks distinct experts, and its weights
            # are finite, not negative and not all zero (zeros: the kernel gave ids only).
            repeated = torch.zeros(ids.shape[:2], dtype = torch.bool, device = ids.device)
            for shift in range(1, ids.shape[-1] // 2 + 1):
                repeated |= (ids == ids.roll(shift, -1)).any(-1)
            repeated &= ids[..., 0] >= 0
            ids.masked_fill_(repeated.unsqueeze(-1), -1)
            usable = torch.isfinite(weights).all(-1) & (weights >= 0).all(-1) & (weights > 0).any(-1) & (ids[..., 0] >= 0)
            weights.masked_fill_(~usable.unsqueeze(-1), float("nan"))
            # Same stream as the next write to the log, which therefore waits for these copies.
            self.chunks.append(tuple(
                x.to("cpu", non_blocking = True, copy = True) for x in (ids, weights, repeated.sum())
            ))
            self.used = 0

    def finish(self):
        """{request number: (positions, log rows)}, ids and weights [rows, layers, top k] of everything since start."""
        self._flush()
        chunks, steps, known = self.chunks, self.steps, self.numbers
        self.start()
        if not steps:
            return {}, None, None, 0
        if self.log_ids.device.type == "cuda":
            torch.cuda.current_stream(self.log_ids.device).synchronize()
        ids, weights = ([c[i].numpy() for c in chunks] for i in range(2))
        ids, weights = (x[0] if len(x) == 1 else np.concatenate(x) for x in (ids, weights))
        numbers, last, row = [], None, None
        for request_ids, _, _ in steps:
            if request_ids is not last:
                last, row = request_ids, np.array([known.get(r, -1) for r in request_ids], dtype = np.int64)
            numbers.append(row)
        counts = np.concatenate([np.diff(s[2]) for s in steps]).astype(np.int64)
        starts = np.concatenate([s[1] for s in steps]).astype(np.int64)
        owner = np.repeat(np.concatenate(numbers), counts)
        positions = np.arange(len(owner)) + np.repeat(starts - (np.cumsum(counts) - counts), counts)
        # Stable: of a token computed twice (a preempted request) the later row is written last.
        order = np.argsort(owner, kind = "stable")
        owner = owner[order]
        return {
            int(owner[part[0]]): (positions[order[part]], order[part])
            for part in np.split(np.arange(len(owner)), np.flatnonzero(np.diff(owner)) + 1) if owner[part[0]] >= 0
        }, ids, weights, sum(int(c[2]) for c in chunks)


class _RolloutCaptureScheduler:
    """vLLM's scheduler connector: the rows never pass through it, so any cached KV block may be used."""

    def __init__(self, capture):
        self.capture = capture

    def build_connector_meta(self, *args, **kwargs):
        return None

    def flush_metadata(self):
        return None

    def max_cache_hit(self, request):
        return request.num_tokens - 1

    def cap_external_hit(self, request, num_local, num_external):
        return num_external

    def request_loading(self, *args, **kwargs):
        pass

    def take_output(self, request, output = None):
        # The request's number travels with its first output; generate's wrapper swaps it for the rows.
        numbers = self.capture.numbers
        if request.request_id in numbers:
            return None
        numbers[request.request_id] = number = len(numbers)
        return np.array([number], dtype = np.int64)

    def request_finished(self, request):
        pass

    def objects_dropped(self, keys):
        pass

    def loads_failed(self, request_ids):
        pass

    def reset(self, *args, **kwargs):
        pass


def _fill_cached_prefixes(found):
    """A prefix cache hit computes nothing: take those rows from a sequence of this rollout that did compute them."""
    complete = [f for f in found if f[2] == 0]
    for item in sorted((f for f in found if f[2] > 0), key = lambda f: f[2]):
        tokens, routes, gap = item
        prefix = tokens[:gap]
        for other, source, _ in complete:
            if len(other) > gap and other[:gap] == prefix:
                routes.ids[:gap], routes.weights[:gap] = source.ids[:gap], source.weights[:gap]
                complete.append(item)
                break


def attach_routes(capture, request_outputs):
    """Swaps the request numbers in the outputs for the rows of their sequences; returns the repeated rows found."""
    rows, ids, weights, repeated = capture.finish()
    found = []
    for request_output in request_outputs:
        prompt = list(getattr(request_output, "prompt_token_ids", None) or ())
        for completion in getattr(request_output, "outputs", None) or ():
            number = getattr(completion, "routed_experts", None)
            completion.routed_experts = None
            if number is None or len(number) != 1 or int(number[0]) not in rows:
                continue
            tokens = prompt + list(completion.token_ids or ())
            positions, index = rows[int(number[0])]
            # The step after a request's last token may have run already.
            keep = positions < len(tokens)
            positions, index = positions[keep], index[keep]
            own_ids = np.full((len(tokens), *ids.shape[1:]), -1, dtype = np.int16)
            own_weights = np.full((len(tokens), *ids.shape[1:]), np.nan, dtype = np.float32)
            own_ids[positions], own_weights[positions] = ids[index], weights[index]
            completion.routed_experts = CapturedRoutes(own_ids, own_weights)
            found.append((tokens, completion.routed_experts, int(positions.min()) if len(positions) else 0))
    _fill_cached_prefixes(found)
    return repeated


def _single_gpu(vllm_config):
    parallel = vllm_config.parallel_config
    return all(
        int(getattr(parallel, name, 1) or 1) == 1
        for name in ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size")
    ) and vllm_config.speculative_config is None and vllm_config.kv_transfer_config is None \
        and vllm_config.aux_output_config.object_key_prefix is None


def install_rollout_capture():
    """Replaces the two connectors vLLM builds for enable_return_routed_experts. False: vLLM's own stay."""
    if os.environ.get(ROLLOUT_CAPTURE_ENV, "1") == "0":
        return False
    try:
        from vllm.distributed.aux_output_connector import connector, worker
        from vllm.model_executor.layers.fused_moe import routed_experts_capturer as capturer
        from vllm.v1.core.sched import scheduler
        from vllm.v1.worker.gpu import model_runner
        make_scheduler, make_worker = scheduler.create_aux_output_scheduler_connector, model_runner.get_aux_output_connector
        if getattr(make_worker, "_unsloth_rollout_capture", False):
            return True
        known = connector.AuxOutputSchedulerConnector.__abstractmethods__ <= _SCHEDULER_METHODS \
            and worker.AuxOutputWorkerConnector.__abstractmethods__ <= _WORKER_METHODS
        shape_fn = inspect.unwrap(capturer._get_routed_experts_shape)
        bind = capturer.bind_routed_experts_capturer
    except Exception:
        return False
    if not known:
        return False

    def get_aux_output_connector(model, vllm_config, *args, **kwargs):
        global _ACTIVE
        _ACTIVE = None
        if _single_gpu(vllm_config):
            try:
                _ACTIVE = _RolloutCapture(model, vllm_config, shape_fn(vllm_config), bind)
                return _ACTIVE
            except torch.OutOfMemoryError:
                raise
            except Exception as error:
                warnings.warn(f"Unsloth: routing replay uses vLLM's own capture: {type(error).__name__}: {error}")
        return make_worker(model, vllm_config, *args, **kwargs)

    def create_aux_output_scheduler_connector(vllm_config, *args, **kwargs):
        # The worker's is built first, when the KV cache is sized.
        if _ACTIVE is not None and _single_gpu(vllm_config):
            return _RolloutCaptureScheduler(_ACTIVE)
        return make_scheduler(vllm_config, *args, **kwargs)

    get_aux_output_connector._unsloth_rollout_capture = True
    model_runner.get_aux_output_connector = get_aux_output_connector
    scheduler.create_aux_output_scheduler_connector = create_aux_output_scheduler_connector
    return True


def rollout_capture_of(llm):
    """The capture this engine writes to, None when it uses vLLM's own."""
    core = getattr(getattr(getattr(llm, "llm_engine", None), "engine_core", None), "engine_core", None)
    connector = getattr(getattr(core, "scheduler", None), "aux_output_connector", None)
    return connector.capture if isinstance(connector, _RolloutCaptureScheduler) else None
