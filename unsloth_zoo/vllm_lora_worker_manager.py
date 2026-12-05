# From https://github.com/vllm-project/vllm/pull/12609
from contextlib import contextmanager
from typing import Any, Dict, List, Literal, Optional, Set, Type, Union

import torch
try:
    from vllm.adapter_commons.utils import (add_adapter_worker,
                                            apply_adapters_worker,
                                            list_adapters_worker,
                                            set_active_adapters_worker)
except ImportError:
    add_adapter_worker = apply_adapters_worker = list_adapters_worker = set_active_adapters_worker = None
try:
    from vllm.adapter_commons.worker_manager import AbstractWorkerManager
except ImportError:
    # Fallback dummy base class when vLLM's AbstractWorkerManager import fails; see vllm-project/vllm PR 25045.
    class AbstractWorkerManager:
        def __init__(self, device):
            self.device = device

# Guard vLLM imports so this module imports without vLLM (real LoRA work needs it).
try:
    from vllm.config import LoRAConfig, VllmConfig
except ImportError:
    class LoRAConfig: pass
    class VllmConfig: pass
try:
    from vllm.logger import init_logger
except ImportError:
    import logging
    def init_logger(name): return logging.getLogger(name)
try:
    from vllm.lora.models import (LoRAModel, LoRAModelManager,
                                LRUCacheLoRAModelManager, create_lora_manager)
except ImportError:
    # Newer vLLM moved/split lora methods; see vllm-project/vllm PR 30253.
    try:
        from vllm.lora.lora_model import LoRAModel
        from vllm.lora.model_manager import LoRAModelManager, LRUCacheLoRAModelManager, create_lora_manager
    except ImportError:
        class LoRAModel: pass
        class LoRAModelManager: pass
        class LRUCacheLoRAModelManager: pass
        def create_lora_manager(*args, **kwargs):
            raise RuntimeError("vLLM is required for LoRA worker manager")
try:
    from vllm.lora.peft_helper import PEFTHelper
except ImportError:
    class PEFTHelper: pass
try:
    from vllm.lora.request import LoRARequest
except ImportError:
    class LoRARequest: pass
try:
    from vllm.lora.utils import get_adapter_absolute_path
except ImportError:
    def get_adapter_absolute_path(*args, **kwargs):
        raise RuntimeError("vLLM is required for LoRA worker manager")

logger = init_logger(__name__)

import inspect
import os
import functools

@functools.lru_cache(None)
def _dummy_lora_has_scaling_factor(create_dummy_lora):
    # vLLM's create_dummy_lora has two signatures, with or without scaling_factor; this checks which one is installed.
    keys = inspect.signature(create_dummy_lora).parameters.keys()
    return "scaling_factor" in keys
pass

def dummy_lora_has_scaling_factor(create_dummy_lora):
    # Cache on the plain function: a bound method key pins its adapter manager and the whole model.
    return _dummy_lora_has_scaling_factor(getattr(create_dummy_lora, "__func__", create_dummy_lora))
pass

def _drop_stacked_weight_maps(mapper):
    """Return `mapper` with its stacked weight maps removed, or None.

    vLLM >= 0.25.0 folds q/k/v into qkv_proj and gate/up into gate_up_proj via
    `orig_to_new_stacked`. LoRA loading maps names without the shard id, so the
    constituents collide onto one key, the packed module holds a single 2D
    lora_a instead of a list, and set_lora dies on `lora_a_i.shape[1]` with
    `IndexError: tuple index out of range`.

    vLLM's own worker_manager strips them first, with `get_unstacked_mapper` on
    0.25.0 - 0.28.x and `get_rename_mapper` from 0.29.0.
    """
    if mapper is None: return None
    for name in ("get_rename_mapper", "get_unstacked_mapper"):
        method = getattr(mapper, name, None)
        if callable(method): return method()
    # Renamed again: drop the maps ourselves.
    if hasattr(mapper, "orig_to_new_stacked"):
        try:
            import dataclasses
            return dataclasses.replace(mapper, orig_to_new_stacked = {})
        except Exception:
            pass
    return mapper
pass

def _tensors_vllm_may_scale(tensors, lora_dtype):
    """Copy tensors vLLM would alias, except A matrices: its optimize() scales lora_B in place on the live adapter."""
    if os.environ.get("UNSLOTH_VLLM_LORA_TENSORS_COPY", "1") == "0": return tensors
    if isinstance(lora_dtype, str): lora_dtype = getattr(torch, lora_dtype, None)
    def aliased(name, tensor):
        if ".lora_A." in name or name.endswith("lora_embedding_A"): return False
        return isinstance(tensor, torch.Tensor) and (not isinstance(lora_dtype, torch.dtype) or tensor.dtype == lora_dtype)
    if not any(aliased(name, tensor) for name, tensor in tensors.items()): return tensors
    return {name: tensor.clone() if aliased(name, tensor) else tensor for name, tensor in tensors.items()}
pass

# Bytes of adapter tensors moved to host memory after activation (engagement count for tests / logs).
LORA_HOST_OFFLOAD_STATS = {"adapters": 0, "bytes": 0}


def _on_accelerator(tensor):
    return tensor.device.type not in ("cpu", "meta")


def _host_offload_lora_model(lora_model):
    """After activate_adapter vLLM serves the adapter from its own slot buffers; the registered LoRAModel is only read
    again if the slot is reused. An in-memory adapter (lora_tensors, Unsloth's per-step sync) keeps its tensors on the
    GPU, a second resident copy of the adapter (about 1.5 GiB for Qwen3-30B-A3B with expert LoRA at r = 16); move
    them to host memory, where vLLM's own checkpoint loads keep them. UNSLOTH_VLLM_LORA_HOST_OFFLOAD=0 keeps them."""
    if lora_model is None or os.environ.get("UNSLOTH_VLLM_LORA_HOST_OFFLOAD", "1") == "0": return 0
    moved = 0
    def host(t):
        nonlocal moved
        if isinstance(t, torch.Tensor) and _on_accelerator(t):
            moved += t.numel() * t.element_size()
            return t.to("cpu", copy = True)
        if isinstance(t, list): return [host(x) for x in t]
        if isinstance(t, tuple): return tuple(host(x) for x in t)
        return t
    for layer in list(getattr(lora_model, "loras", {}).values()):
        for attr in ("lora_a", "lora_b", "embeddings_tensor", "weight", "bias"):
            if hasattr(layer, attr):
                value = getattr(layer, attr)
                new = host(value)
                if new is not value: setattr(layer, attr, new)
    if moved:
        LORA_HOST_OFFLOAD_STATS["adapters"] += 1
        LORA_HOST_OFFLOAD_STATS["bytes"] += moved
    return moved
pass


def _activate_and_offload(adapter_manager, adapter_id):
    """activate_adapter, then the activated adapter's tensors to host memory (_host_offload_lora_model)."""
    result = adapter_manager.activate_adapter(adapter_id)
    try:
        registered = getattr(adapter_manager, "_registered_adapters", None)
        lora_model = registered.get(adapter_id) if registered is not None else None
        _host_offload_lora_model(lora_model)
    except Exception as exc:
        logger.debug(f"Unsloth: kept LoRA adapter {adapter_id} on its device ({type(exc).__name__}: {exc})")
    return result
pass

def _call_create_lora_manager(model, vllm_config, **kwargs):
    sig = inspect.signature(create_lora_manager)
    if "vllm_config" in sig.parameters:
        return create_lora_manager(model, vllm_config = vllm_config, **kwargs)
    return create_lora_manager(model, **kwargs)
pass

class WorkerLoRAManager(AbstractWorkerManager):
    """WorkerLoRAManager that manages LoRA models on the worker side.

    Every request, the requested LoRAs will be loaded (unless they are already
    loaded), and every other LoRA will be unloaded."""

    _manager_cls: Type[LoRAModelManager] = LoRAModelManager

    @contextmanager
    def dummy_lora_cache(self):
        """Use this context manager to reuse the dummy lora model
        to avoid creating it repeatedly."""
        self._cached_dummy_lora = None
        yield
        self._cached_dummy_lora = False

    @property
    def is_enabled(self) -> bool:
        return True

    def create_lora_manager(
        self,
        model: torch.nn.Module,
        vllm_config = None,
        *args,
        **kwargs,
    ) -> Any:
        lora_manager = _call_create_lora_manager(
            model,
            vllm_config,
            max_num_seqs=self.max_num_seqs,
            max_num_batched_tokens=self.max_num_batched_tokens,
            vocab_size=self.vocab_size,
            lora_config=self.lora_config,
            device=self.device,
            lora_manager_cls=self._manager_cls,
        )
        self._adapter_manager = lora_manager
        return lora_manager.model

    def _load_adapter(self, lora_request: LoRARequest) -> LoRAModel:
        try:
            model = self._adapter_manager.model
            try:
                supported_lora_modules = model.supported_lora_modules
                packed_modules_mapping = model.packed_modules_mapping
            except:
                # vLLM 0.8.0 changed to self._adapter_manager
                supported_lora_modules = self._adapter_manager.supported_lora_modules
                packed_modules_mapping = self._adapter_manager.packed_modules_mapping
            pass
            expected_lora_modules: List[str] = []
            for module in supported_lora_modules:
                if module in packed_modules_mapping:
                    expected_lora_modules.extend(
                        packed_modules_mapping[module])
                else:
                    expected_lora_modules.append(module)

            expected_lora_modules = list(set(expected_lora_modules))

            if lora_request.lora_path:
                lora_path = get_adapter_absolute_path(lora_request.lora_path)

                peft_helper = PEFTHelper.from_local_dir(
                    lora_path, self.max_position_embeddings)
            else:
                lora_request.lora_config["vllm_max_position_embeddings"] = self.max_position_embeddings
                peft_helper = PEFTHelper.from_dict(lora_request.config)
            peft_helper.validate_legal(self.lora_config)

            # For some models like Qwen2VL, we need hf_to_vllm_mapper for correct
            # lora loading, but only its renames. See _drop_stacked_weight_maps.
            hf_to_vllm_mapper = None
            if (hasattr(model, "hf_to_vllm_mapper")
                    and model.hf_to_vllm_mapper is not None):
                hf_to_vllm_mapper = _drop_stacked_weight_maps(model.hf_to_vllm_mapper)

            lora_extra_vocab_size = getattr(self.lora_config, "lora_extra_vocab_size", 0)
            kwargs = {
                "lora_model_id": lora_request.lora_int_id,
                "peft_helper": peft_helper,
                "dtype": self.lora_config.lora_dtype,
                "weights_mapper": hf_to_vllm_mapper,
            }

            if getattr(lora_request, "lora_tensors", None) is not None:
                load_method = self._lora_model_cls.from_lora_tensors
                kwargs["tensors"] = _tensors_vllm_may_scale(lora_request.lora_tensors, self.lora_config.lora_dtype)
                kwargs["device"] = None # Keep whatever the original device was
            else:
                load_method = self._lora_model_cls.from_local_checkpoint
                kwargs["lora_dir"] = lora_path
                kwargs["expected_lora_modules"] = expected_lora_modules
                kwargs["device"] = "cpu" # Local checkpoint is CPU

            # Check signature for backward compatibility
            sig = inspect.signature(load_method)
            if "model_vocab_size" in sig.parameters:
                kwargs["model_vocab_size"] = self.vocab_size + lora_extra_vocab_size
            else:
                kwargs["target_embedding_padding"] = self.vocab_size + lora_extra_vocab_size
                kwargs["embedding_modules"] = self.embedding_modules
                kwargs["embedding_padding_modules"] = self.embedding_padding_modules

            lora = load_method(**kwargs)

        except FileNotFoundError as e:
            # FileNotFoundError should be raised if both
            # - No adapter found to download from huggingface (or in
            #       offline mode)
            # - No local adapter files found at `lora_request.lora_path`
            # For NotFoundError
            raise ValueError(
                f"Loading lora {lora_request.lora_name} failed: No adapter "
                f"found for {lora_path}") from e
        except Exception as e:
            # For BadRequestError
            raise e

        if getattr(lora, 'extra_vocab_size', 0) > lora_extra_vocab_size:
            raise ValueError(f"LoRA added vocab size {lora.extra_vocab_size} "
                             f"is greater than lora_extra_vocab_size "
                             f"{lora_extra_vocab_size}.")

        return lora

    def add_dummy_lora(self, lora_request: LoRARequest, rank: int) -> bool:
        if lora_request.lora_int_id in self.list_adapters():
            return False
        if isinstance(self._cached_dummy_lora, LoRAModel):
            dummy_lora = self._cached_dummy_lora.clone(
                lora_request.lora_int_id)
        else:
            f = self._adapter_manager.create_dummy_lora
            if dummy_lora_has_scaling_factor(f):
                dummy_lora = f(
                    lora_id = lora_request.lora_int_id,
                    rank = rank,
                    scaling_factor = 1,
                    embedding_modules = self.embedding_modules,
                )
            else:
                dummy_lora = f(
                    lora_id = lora_request.lora_int_id,
                    rank = rank,
                    # scaling_factor = 1,
                    embedding_modules = self.embedding_modules,
                )
            if self._cached_dummy_lora is None:
                self._cached_dummy_lora = dummy_lora
        return self._adapter_manager.add_adapter(dummy_lora)

    def get_dummy_lora_warmup_rank(self, default_rank: int) -> int:
        # vLLM >= 0.23 queries this before LoRA warmup profiling; older vLLM has
        # no such method on the model manager, so fall back to the given rank.
        manager = getattr(self, "_adapter_manager", None)
        inner = getattr(manager, "get_dummy_lora_warmup_rank", None)
        return inner(default_rank) if inner is not None else default_rank

    def pin_adapter(self, adapter_id: int) -> bool:
        return self._adapter_manager.pin_adapter(adapter_id)

    def set_active_adapters(self, requests: Set[Any],
                            mapping: Optional[Any]) -> None:
        if set_active_adapters_worker:
            set_active_adapters_worker(requests, mapping, self._apply_adapters,
                                   self._adapter_manager.set_adapter_mapping)
        else:
            self._apply_adapters(requests)
            if mapping is not None:
                self._adapter_manager.set_adapter_mapping(mapping)

    def supports_tower_connector_lora(self) -> bool:
        manager = getattr(self, '_adapter_manager', None)
        if manager is None:
            return False
        return (
            getattr(manager, 'supports_mm', False)
            and getattr(manager, 'supports_tower_connector_lora', False)
        )

    def _apply_adapters(self, adapter_requests: Set[Any]) -> None:
        if apply_adapters_worker:
            apply_adapters_worker(adapter_requests, self.list_adapters,
                                self._adapter_manager.adapter_slots,
                                self.remove_adapter, self.add_adapter)
        else:
            existing_adapters = self.list_adapters()
            models_map = {
                adapter_request.adapter_id: adapter_request
                for adapter_request in adapter_requests if adapter_request
            }
            if len(models_map) > self._adapter_manager.adapter_slots:
                raise RuntimeError(
                    f"Number of requested models ({len(models_map)}) is greater "
                    "than the number of GPU model slots "
                    f"({self._adapter_manager.adapter_slots}).")
            requested_ids = set(models_map)
            for adapter_id in existing_adapters - requested_ids:
                self.remove_adapter(adapter_id)
            for adapter_id in requested_ids - existing_adapters:
                self.add_adapter(models_map[adapter_id])

    def add_adapter(self, adapter_request: Any) -> bool:
        if add_adapter_worker:
            return add_adapter_worker(adapter_request, self.list_adapters,
                                      self._load_adapter,
                                      self._adapter_manager.add_adapter,
                                      functools.partial(_activate_and_offload, self._adapter_manager))
        else:
            if adapter_request.adapter_id in self.list_adapters():
                return False
            loaded_adapter = self._load_adapter(adapter_request)
            loaded = self._adapter_manager.add_adapter(loaded_adapter)
            _activate_and_offload(self._adapter_manager, loaded_adapter.id)
            return loaded

    def remove_adapter(self, adapter_id: int) -> bool:
        return self._adapter_manager.remove_adapter(adapter_id)

    def remove_all_adapters(self):
        self._adapter_manager.remove_all_adapters()

    def list_adapters(self) -> Set[int]:
        if list_adapters_worker:
            return list_adapters_worker(self._adapter_manager.list_adapters)
        else:
            return set(self._adapter_manager.list_adapters())


# from vllm try to import WorkerLoRAManager
try:
    from vllm.lora.worker_manager import WorkerLoRAManager as vllm_WorkerLoRAManager
except:
    vllm_WorkerLoRAManager = None
pass

def old_init(
    self,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    vocab_size: int,
    lora_config: LoRAConfig,
    device: torch.device,
    embedding_modules: Dict[str, str],
    embedding_padding_modules: List[str],
    lora_model_cls: Type[LoRAModel] = LoRAModel,
    max_position_embeddings: Optional[int] = None,
):
    self._lora_model_cls = lora_model_cls
    self.embedding_modules = embedding_modules
    self.embedding_padding_modules = embedding_padding_modules
    self._cached_dummy_lora: Union[None, Literal[False], LoRAModel] = False
    self.max_num_seqs = max_num_seqs
    self.max_num_batched_tokens = max_num_batched_tokens
    self.vocab_size = vocab_size
    self.lora_config = lora_config
    self.max_position_embeddings = max_position_embeddings
    AbstractWorkerManager.__init__(self, device)
    # Lazily initialized by create_lora_manager.
    self._adapter_manager: LoRAModelManager

def new_init(
    self,
    vllm_config: VllmConfig,
    device: torch.device,
    embedding_modules: dict[str, str],
    embedding_padding_modules: Optional[list[str]] = [],
    lora_model_cls: type[LoRAModel] = LoRAModel,
):

    old_init(
        self,
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs,
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens,
        vocab_size = vllm_config.model_config.get_vocab_size(),
        lora_config = vllm_config.lora_config,
        device = device,
        embedding_modules = embedding_modules,
        embedding_padding_modules = embedding_padding_modules,
        lora_model_cls = lora_model_cls,
        max_position_embeddings = vllm_config.model_config.hf_config.get_text_config().max_position_embeddings,
    )


if vllm_WorkerLoRAManager is not None:
    vllm_WorkerLoRAManager_signature = inspect.signature(vllm_WorkerLoRAManager.__init__)
    vllm_WorkerLoRAManager_signature_keys = vllm_WorkerLoRAManager_signature.parameters.keys()
    if "vllm_config" in vllm_WorkerLoRAManager_signature_keys:
        WorkerLoRAManager.__init__ = new_init
    else:
        WorkerLoRAManager.__init__ = old_init


class LRUCacheWorkerLoRAManager(WorkerLoRAManager):
    """WorkerLoRAManager that manages LoRA models on the worker side.

    Uses an LRU Cache. Every request, the requested LoRAs will be loaded
    (unless they are already loaded) and least recently used LoRAs will
    be unloaded if the cache is above capacity."""

    _manager_cls: Type[LRUCacheLoRAModelManager] = LRUCacheLoRAModelManager

    def create_lora_manager(
        self,
        model: torch.nn.Module,
        vllm_config = None,
        *args,
        **kwargs,
    ) -> Any:
        lora_manager = _call_create_lora_manager(
            model,
            vllm_config,
            lora_manager_cls=self._manager_cls,
            max_num_seqs=self.max_num_seqs,
            vocab_size=self.vocab_size,
            lora_config=self.lora_config,
            device=self.device,
            max_num_batched_tokens=self.max_num_batched_tokens,
        )
        self._adapter_manager = lora_manager
        return lora_manager.model

    def _apply_adapters(self, lora_requests: Set[LoRARequest]) -> None:
        loras_map = {
            lora_request.lora_int_id: lora_request
            for lora_request in lora_requests if lora_request
        }
        if len(loras_map) > self._adapter_manager.lora_slots:
            raise RuntimeError(
                f"Number of requested LoRAs ({len(loras_map)}) is greater "
                "than the number of GPU LoRA slots "
                f"({self._adapter_manager.lora_slots}).")
        for lora in loras_map.values():
            self.add_adapter(lora)

    def add_adapter(self, lora_request: LoRARequest) -> bool:
        if lora_request.lora_int_id not in self.list_adapters():
            # Load the new adapter first to ensure it is actually valid, before
            # evicting any existing adapters.
            # This may cause the # of loaded lora adapters to very temporarily
            # exceed `--max-cpu-loras`.
            lora = self._load_adapter(lora_request)

            # Loading succeeded, now check if we will exceed cache capacity and
            # evict if the oldest adapter if so
            if len(self._adapter_manager) + 1 > self._adapter_manager.capacity:
                assert isinstance(self._adapter_manager,
                                  LRUCacheLoRAModelManager)
                self._adapter_manager.remove_oldest_adapter()
            # Then add the new adapter to the cache
            loaded = self._adapter_manager.add_adapter(lora)
        else:
            # If the lora is already loaded, just touch it to
            # update its position in the caches
            loaded = self._adapter_manager.get_adapter(
                lora_request.lora_int_id) is not None
        _activate_and_offload(self._adapter_manager, lora_request.lora_int_id)
        return loaded
