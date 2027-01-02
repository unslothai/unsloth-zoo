"""Optional inference-only Ascend BF16 RMSNorm."""
from pathlib import Path

import torch
import torch_npu  # Loads the registered NPU allocator and stream implementation.

torch.ops.load_library(str(Path(__file__).with_name("ops.so")))


def rms_norm(x, weight, eps):
    """Return fresh normalized activations, or None for unsupported inputs."""
    if x.device.type != "npu" or weight.device != x.device or torch.is_grad_enabled():
        return None
    return torch.ops.unsloth_pto_rmsnorm.forward(x, weight, eps)
