# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import platform

# An installed `tests` package would shadow ours.
from mlx_simulation import _spoof_apple_silicon_platform


def test_the_toolchain_still_sees_the_real_host():
    _spoof_apple_silicon_platform()

    real_machine = platform._orig_machine_for_mlx_shim()
    real_system = platform._orig_system_for_mlx_shim()

    assert platform.machine() == real_machine
    assert platform.system() == real_system


def test_the_gate_still_sees_apple_silicon():
    _spoof_apple_silicon_platform()

    namespace = {"__name__": "unsloth_zoo.mlx.runtime", "platform": platform}
    exec("machine = platform.machine()\nsystem = platform.system()", namespace)

    assert namespace["machine"] == "arm64"
    assert namespace["system"] == "Darwin"


def test_inductor_observes_the_real_machine(monkeypatch):
    import torch                                          # noqa: F401  (loads _inductor)
    from torch._inductor import cpu_vec_isa

    _spoof_apple_silicon_platform()

    namespace = {"__name__": cpu_vec_isa.__name__, "platform": platform}
    exec("machine = platform.machine()", namespace)
    assert namespace["machine"] == platform._orig_machine_for_mlx_shim()

    # Some hosts support no ISA.
    cpu_vec_isa.valid_vec_isa_list.cache_clear()
    observed = cpu_vec_isa.valid_vec_isa_list()
    monkeypatch.setattr(platform, "machine", platform._orig_machine_for_mlx_shim)
    cpu_vec_isa.valid_vec_isa_list.cache_clear()
    expected = cpu_vec_isa.valid_vec_isa_list()
    assert observed == expected, (
        "inductor derived a different vector ISA list than the real host gives, "
        "so the spoof reached it and every torch.compile in this process would "
        "emit uncompilable at::vec code"
    )


def test_other_modules_in_the_same_package_still_see_the_real_host():
    _spoof_apple_silicon_platform()

    for module in ("unsloth_zoo.llama_cpp", "unsloth_zoo.device_type",
                   "unsloth.models.loader", "unsloth_zoo"):
        namespace = {"__name__": module, "platform": platform}
        exec("machine = platform.machine()\nsystem = platform.system()", namespace)
        assert namespace["machine"] == platform._orig_machine_for_mlx_shim(), module
        assert namespace["system"] == platform._orig_system_for_mlx_shim(), module
