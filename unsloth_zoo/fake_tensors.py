# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import torch

_stack_len = getattr(torch._C, "_len_torch_dispatch_stack", lambda: 0)
# torch 2.14 and 2.15 also have _C._is_fake_tensor, but Dynamo breaks the graph on it.
if hasattr(torch._dynamo.config, "use_cpp_fake_tensor"):
    cpp_is_fake = torch._C._is_fake_tensor
    _get_mode, _FAKE = torch._C._get_dispatch_mode, torch._C._TorchDispatchModeKey.FAKE

    def dispatch_modes_active():
        return _stack_len() or int(_get_mode(_FAKE) is not None)
else:
    cpp_is_fake = None
    dispatch_modes_active = _stack_len


def is_cpp_fake_tensor(x):
    return cpp_is_fake is not None and isinstance(x, torch.Tensor) and cpp_is_fake(x)
