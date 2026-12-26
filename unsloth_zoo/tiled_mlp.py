# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


from unsloth_zoo.memory_budget import (  # noqa: F401  (re-exported for remote-code saves and external imports)
    _default_target_gb,
    _host_target_gb,
    get_max_flat_qlen,
)
from unsloth_zoo.tiling_registry import install as _install, install_module as _install_module, parse_mode

# Released Unsloth imports these at module level.
from unsloth_zoo._legacy_tiled_mlp import (  # noqa: F401
    TiledMLP,
    _mxfp4_instance_forward,
    is_custom_module,
    torch_amp_custom_bwd,
    torch_amp_custom_fwd,
)

__all__ = [
    "patch_tiled_mlp",
    "patch_mlp",
    "get_max_flat_qlen",
]


def patch_tiled_mlp(model, patch_options_str = "arctic", padded_length = 128):
    _install(model, parse_mode(patch_options_str, padded_length = padded_length))
    return model


def patch_mlp(mlp_module, target_arctic = True, target_gb = None, padded_length = 128):
    """The module must be token-local."""
    if target_arctic:
        mode = "arctic"
    elif target_gb is not None:
        mode = f"target:{float(target_gb)}"
    else:
        mode = "auto"
    return _install_module(mlp_module, parse_mode(mode, padded_length = padded_length))
