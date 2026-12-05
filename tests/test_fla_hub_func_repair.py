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

"""With the kernels package installed, transformers' hub decorator turns torch_chunk_gated_delta_rule into a
kernels Func module whose forward closes over the dispatcher. A modeling module imported before Zoo swaps an
fla kernel (ROCm float32 router, CPU torch path) must still be re-resolved to the live kernel."""

import os
import subprocess
import sys
import textwrap

import pytest

_SCRIPT = textwrap.dedent(
    """
    import os, sys, types, importlib.machinery
    os.environ["USE_HUB_KERNELS"] = "YES"
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")
    import torch
    try:
        import kernels  # noqa: F401
        from transformers.integrations.hub_kernels import use_kernel_func_from_hub_with_fallback  # noqa: F401
    except ImportError as e:
        print("SKIP", e); sys.exit(0)

    def old_fla(q, k, v, g, beta = None, **kwargs):
        raise AssertionError("stale fla callable")

    def new_fla(q, k, v, g, beta = None, **kwargs):
        raise AssertionError("not called")

    root = types.ModuleType("fla")
    root.__path__ = []
    root.__spec__ = importlib.machinery.ModuleSpec("fla", loader = None, is_package = True)
    ops = types.ModuleType("fla.ops")
    ops.__path__ = []
    gdn = types.ModuleType("fla.ops.gated_delta_rule")
    gdn.chunk_gated_delta_rule = old_fla
    gdn.fused_recurrent_gated_delta_rule = old_fla
    gdn.recurrent_gated_delta_rule = old_fla
    root.ops, ops.gated_delta_rule = ops, gdn
    for m in (root, ops, gdn):
        sys.modules[m.__name__] = m

    from transformers.models.qwen3_next import modeling_qwen3_next as model
    if not isinstance(model.torch_chunk_gated_delta_rule, torch.nn.Module):
        print("SKIP hub decorator did not produce a kernels Func"); sys.exit(0)

    def implementation(exposed):
        forward = type(exposed).forward
        func = dict(zip(forward.__code__.co_freevars, forward.__closure__))["func"].cell_contents
        return dict(zip(func.__code__.co_freevars, func.__closure__))["implementation"].cell_contents

    exposed = model.torch_chunk_gated_delta_rule
    assert implementation(exposed) is old_fla
    gdn.chunk_gated_delta_rule = new_fla
    from unsloth_zoo.temporary_patches import fla_vendor
    repaired = fla_vendor._repair_kernel_hub_closures(("qwen3_next",))
    assert "qwen3_next.torch_chunk_gated_delta_rule" in repaired, repaired
    # Same Func object: kernelize() swaps forward on it / routes by its id.
    assert model.torch_chunk_gated_delta_rule is exposed
    assert implementation(exposed) is new_fla
    assert fla_vendor._repair_kernel_hub_closures(("qwen3_next",)) == ()
    print("OK")
    """
)


# KDA CPU router and the RDNA1 forced fallback read __wrapped__ / the implementation cell the same way.
_KDA_SCRIPT = textwrap.dedent(
    """
    import os, sys, types, importlib.machinery
    os.environ["USE_HUB_KERNELS"] = "YES"
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")
    import torch
    try:
        import kernels  # noqa: F401
        from transformers.integrations.hub_kernels import use_kernel_func_from_hub_with_fallback  # noqa: F401
        import transformers.models.kimi_linear  # noqa: F401
    except ImportError as e:
        print("SKIP", e); sys.exit(0)

    def fla_kda(q, k, v, g, beta, **kwargs):
        raise AssertionError("CPU tensors reached the fla kernel")

    root = types.ModuleType("fla")
    root.__path__ = []
    root.__spec__ = importlib.machinery.ModuleSpec("fla", loader = None, is_package = True)
    ops = types.ModuleType("fla.ops")
    ops.__path__ = []
    kda = types.ModuleType("fla.ops.kda")
    kda.chunk_kda = kda.fused_recurrent_kda = fla_kda
    root.ops, ops.kda = ops, kda
    for m in (root, ops, kda):
        sys.modules[m.__name__] = m

    from transformers.models.kimi_linear import modeling_kimi_linear as model
    wrapper = model.chunk_kimi_delta_attention
    if not isinstance(wrapper, torch.nn.Module):
        print("SKIP hub decorator did not produce a kernels Func"); sys.exit(0)
    from unsloth_zoo.temporary_patches import fla_vendor
    assert fla_vendor._resolved_implementation(wrapper) is fla_kda
    fla_vendor._install_kda_cpu_torch_path(("kimi_linear",))
    routed = fla_vendor._hub_implementation_cell(wrapper).cell_contents
    assert getattr(routed, fla_vendor._KDA_CPU_INNER, None) is fla_kda, routed
    forced = fla_vendor._force_kernel_hub_fallback(("kimi_linear",))
    assert "transformers.models.kimi_linear.modeling_kimi_linear.chunk_kimi_delta_attention" in forced, forced
    assert not isinstance(model.chunk_kimi_delta_attention, torch.nn.Module)
    print("OK")
    """
)


def _run(script):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    env = dict(os.environ, USE_HUB_KERNELS = "YES", HF_HUB_OFFLINE = "1", TRANSFORMERS_OFFLINE = "1")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", script], env = env, capture_output = True, text = True, timeout = 600,
    )
    lines = result.stdout.strip().splitlines()
    if result.returncode == 0 and lines and lines[-1].startswith("SKIP"):
        pytest.skip(reason = f"needs kernels and the transformers hub decorator: {lines[-1]}")
    assert result.returncode == 0 and lines and lines[-1] == "OK", result.stdout[-2000:] + result.stderr[-4000:]


def test_repair_reaches_dispatcher_inside_kernels_func():
    _run(_SCRIPT)


def test_kda_cpu_router_and_forced_fallback_see_through_kernels_func():
    _run(_KDA_SCRIPT)
