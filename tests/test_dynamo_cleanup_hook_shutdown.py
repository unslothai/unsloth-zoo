# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

dynamo_utils = pytest.importorskip("torch._dynamo.utils")
if not hasattr(dynamo_utils, "_cleanup_owners"):
    pytest.skip("torch without CleanupHook ownership tokens", allow_module_level = True)

from unsloth_zoo.patching_utils import patch_dynamo_cleanup_hook_shutdown


def _fire_after_module_wipe(hook):
    saved = {k: dynamo_utils.__dict__[k] for k in ("_cleanup_owners", "CleanupManager")}
    try:
        for k in saved:
            dynamo_utils.__dict__[k] = None
        hook()
    finally:
        dynamo_utils.__dict__.update(saved)


def test_cleanup_hook_shutdown_safe():
    patch_dynamo_cleanup_hook_shutdown()
    patch_dynamo_cleanup_hook_shutdown()
    assert getattr(dynamo_utils.CleanupHook.__call__, "_unsloth_shutdown_safe", False)

    count = dynamo_utils.CleanupManager.count
    scope = {}
    hook = dynamo_utils.CleanupHook.create(scope, "__unsloth_test_name", 1)
    _fire_after_module_wipe(hook)

    hook()
    assert "__unsloth_test_name" not in scope
    dynamo_utils.CleanupManager.count = count
