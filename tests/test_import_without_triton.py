# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""AMD Windows wheels ship no Triton."""

import os
import subprocess
import sys
import textwrap

import pytest

_NO_TRITON = textwrap.dedent('''
    import importlib.machinery, sys
    _find = importlib.machinery.PathFinder.find_spec.__func__

    def _find_spec(cls, name, path = None, target = None):
        if name == "triton" or name.startswith("triton."):
            return None
        return _find(cls, name, path, target)

    importlib.machinery.PathFinder.find_spec = classmethod(_find_spec)
    for _k in [k for k in sys.modules if k == "triton" or k.startswith("triton.")]:
        del sys.modules[_k]
''')

_CHECK = textwrap.dedent('''
    import importlib.util
    import torch
    import unsloth_zoo.compiler as compiler
    import unsloth_zoo.loss_utils as loss_utils
    import unsloth_zoo.patching_utils  # noqa: F401
    import unsloth_zoo.fused_losses.fused_linear as fl
    assert importlib.util.find_spec("triton") is None
    assert compiler.triton is None and not compiler.OLD_TRITON_VERSION
    assert loss_utils.triton_version is None and not loss_utils.HAS_CUT_CROSS_ENTROPY
    assert not fl._HAS_TRITON
    torch.manual_seed(0)
    h = torch.randn(48, 16, dtype = torch.float64, requires_grad = True)
    w = torch.randn(101, 16, dtype = torch.float64)
    t = torch.randint(0, 101, (48,))
    logps = fl.fused_linear_logprobs(h, w, t)
    logps.sum().backward()
    ref = torch.log_softmax(h.detach() @ w.T, -1).gather(1, t[:, None])[:, 0]
    assert torch.allclose(logps.double(), ref, atol = 1e-6), (logps - ref).abs().max()
    assert torch.isfinite(h.grad).all() and fl.CALLS["torch"] > 0 and fl.CALLS["triton"] == 0
    print("NO_TRITON_OK")
''')


def test_zoo_imports_and_fused_losses_run_without_triton():
    import unsloth_zoo

    if getattr(unsloth_zoo, "DEVICE_TYPE", None) == "mlx":
        pytest.skip("Apple Silicon / MLX stubs Triton for every importer by design")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1")
    # UNSLOTH_ZOO_DISABLE_GPU_INIT also installs the global Triton stub.
    env.pop("UNSLOTH_ZOO_DISABLE_GPU_INIT", None)
    out = subprocess.run([sys.executable, "-c", _NO_TRITON + _CHECK], env = env, capture_output = True,
                         text = True, timeout = 600)
    assert out.returncode == 0 and "NO_TRITON_OK" in out.stdout, (out.stdout[-2000:], out.stderr[-4000:])
