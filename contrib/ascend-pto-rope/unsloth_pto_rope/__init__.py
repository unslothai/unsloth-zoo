"""Optional Ascend BF16 rotary embedding for one-token decoding."""
from pathlib import Path

import torch
import torch_npu  # Register the NPU allocator and current stream.

torch.ops.load_library(str(Path(__file__).with_name("ops.so")))


def try_rope(q, k, cos, sin):
    """Return fresh rotated Q and K, or None if the original implementation should run."""
    if torch.is_grad_enabled() or q.device.type != "npu":
        return None
    if k.device != q.device or cos.device != q.device or sin.device != q.device:
        return None
    result = torch.ops.unsloth_pto_rope.forward(q, k, cos, sin)
    return tuple(result) if result else None
