# From https://github.com/vllm-project/vllm/pull/12609
import warnings
from typing import Optional, Dict

import msgspec
import torch

try:
    # vLLM removed this in https://github.com/vllm-project/vllm/pull/25045
    from vllm.adapter_commons.request import AdapterRequest as adapter_request
except ImportError:
    adapter_request = None


class LoRARequest(
        msgspec.Struct,
        omit_defaults=True,  # type: ignore[call-arg]
        array_like=True):  # type: ignore[call-arg]
    """lora_int_id must be globally unique per adapter; vLLM does not enforce this."""
    if adapter_request is not None:
        __metaclass__ = adapter_request

    lora_name: str
    lora_int_id: int
    lora_path: str = ""
    lora_tensors: Optional[Dict[str, torch.Tensor]] = None
    lora_config: Optional[Dict] = None,
    lora_local_path: Optional[str] = msgspec.field(default=None)
    long_lora_max_len: Optional[int] = None
    base_model_name: Optional[str] = msgspec.field(default=None)
    lora_embeddings: Optional[Dict[str, torch.Tensor]] = None
    # vLLM after 0.36 reads these three on every request. They stay last: the class is packed by position.
    load_inplace: bool = False
    is_3d_lora_weight: bool = False
    lora_version: Optional[str] = None

    @property
    def adapter_id(self):
        return self.lora_int_id

    @property
    def name(self):
        return self.lora_name

    @property
    def path(self):
        return self.lora_path

    @property
    def tensors(self):
        return self.lora_tensors

    @property
    def config(self):
        return self.lora_config

    @property
    def embeddings(self):
        return self.lora_embeddings

    @property
    def local_path(self):
        warnings.warn(
            "The 'local_path' attribute is deprecated "
            "and will be removed in a future version. "
            "Please use 'path' instead.",
            DeprecationWarning,
            stacklevel=2)
        return self.lora_path

    @local_path.setter
    def local_path(self, value):
        warnings.warn(
            "The 'local_path' attribute is deprecated "
            "and will be removed in a future version. "
            "Please use 'path' instead.",
            DeprecationWarning,
            stacklevel=2)
        self.lora_path = value

    def __eq__(self, value: object) -> bool:
        """A reloaded name gets a new lora_int_id while older requests may still run, so compare both."""
        return (
            isinstance(value, self.__class__)
            and self.lora_name == value.lora_name
            and self.lora_int_id == value.lora_int_id
        )

    def __hash__(self) -> int:
        return hash((self.lora_name, self.lora_int_id))
