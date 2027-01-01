# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# PEFT 0.18 imports a class that torchao 0.18 dropped; importing Unsloth repairs that, tests of Zoo alone need this.
SOURCE = """
try:
    import torchao.quantization as _quantization
except ImportError:
    pass
else:
    if not hasattr(_quantization, "LinearActivationQuantizedTensor"):
        _quantization.LinearActivationQuantizedTensor = type("LinearActivationQuantizedTensor", (), {})
"""
