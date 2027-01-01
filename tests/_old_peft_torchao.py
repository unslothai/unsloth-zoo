# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

SOURCE = """
try:
    import torchao.quantization as _quantization
except ImportError:
    pass
else:
    if not hasattr(_quantization, "LinearActivationQuantizedTensor"):
        _quantization.LinearActivationQuantizedTensor = type("LinearActivationQuantizedTensor", (), {})
"""
