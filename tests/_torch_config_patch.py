# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


def patch_torch_config(request, config, name, value):
    patch = config.patch(name, value)
    patch.__enter__()
    request.addfinalizer(lambda: patch.__exit__(None, None, None))
