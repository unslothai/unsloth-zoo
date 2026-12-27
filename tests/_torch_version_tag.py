# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


def drop_rocm_tag(monkeypatch, torch_mod):
    version = str(torch_mod.__version__)
    if "rocm" in version.lower():
        monkeypatch.setattr(
            torch_mod, "__version__", torch_mod.torch_version.TorchVersion(version.split("+")[0])
        )
    plain = getattr(torch_mod.version, "__version__", None)
    if isinstance(plain, str) and "rocm" in plain.lower():
        monkeypatch.setattr(torch_mod.version, "__version__", plain.split("+")[0])
