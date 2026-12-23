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

"""torch 2.16's opt-in C++ fake tensors (CPP_FAKETENSOR=1): their type is torch.Tensor and their mode is not on the
dispatch stack, so type(), isinstance() and _len_torch_dispatch_stack() all miss them."""
import torch

# Not hasattr(torch._C, "_is_fake_tensor"): torch 2.14 and 2.15 have that too, but Dynamo breaks the graph on it.
if hasattr(torch._dynamo.config, "use_cpp_fake_tensor"):
    cpp_is_fake = torch._C._is_fake_tensor
    _FAKE = torch._C._TorchDispatchModeKey.FAKE

    def dispatch_modes_active():
        return torch._C._len_torch_dispatch_stack() or int(torch._C._get_dispatch_mode(_FAKE) is not None)
else:
    cpp_is_fake = None
    dispatch_modes_active = getattr(torch._C, "_len_torch_dispatch_stack", lambda: 0)


def is_cpp_fake_tensor(x):
    return cpp_is_fake is not None and isinstance(x, torch.Tensor) and cpp_is_fake(x)
