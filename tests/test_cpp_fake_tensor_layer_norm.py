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

"""torch 2.16's C++ fake tensors (CPP_FAKETENSOR=1) are plain torch.Tensor objects, so an isinstance check on
FakeTensor misses them and the compiled layer_norm would run on a fake input."""
import pytest
import torch

if not hasattr(torch._dynamo.config, "use_cpp_fake_tensor"):
    pytest.skip("needs torch 2.16's C++ FakeTensorMode", allow_module_level = True)

from torch._subclasses.fake_tensor import FakeTensorMode
from unsloth_zoo import patch_torch_functions as ptf


@pytest.mark.parametrize("cpp", [False, True])
def test_layer_norm_sees_a_fake_outside_its_mode(cpp):
    real = torch.ones(2, 4)
    # config.patch, not monkeypatch: its undo deletes a torch config entry instead of restoring it.
    with torch._dynamo.config.patch(use_cpp_fake_tensor = cpp):
        mode = FakeTensorMode()
    assert (type(mode).__name__ == "CppFakeTensorMode") == cpp
    fake = mode.from_tensor(real)
    assert ptf._in_fake_or_proxy_mode(fake)
    assert not ptf._in_fake_or_proxy_mode(real)
