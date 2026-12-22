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
