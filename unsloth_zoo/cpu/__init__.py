# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""For no accelerator or UNSLOTH_FORCE_CPU=1; else not imported."""

from .runtime import (
    apply_cpu_security_patches,
    cpu_capabilities,
    cpu_bf16_supported,
    cpu_bnb_4bit_supported,
    cpu_compute_cores,
    cpu_performance_cores,
    cpu_heap_reuse,
    trim_heap_when_freed,
    fit_cpu_allocator,
    fit_cpu_threads,
)
from .loader import FastCPUModel
from .trainer import install_cpu_training_defaults
from unsloth_zoo.pillow_gray16 import patch_pillow_gray16

apply_cpu_security_patches()
patch_pillow_gray16()
