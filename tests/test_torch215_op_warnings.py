# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import warnings

import torch


def _op_warning():
    a, b, out = torch.ones(2), torch.ones(2), torch.empty(3)
    torch.ops.aten.add.out(a, b, out = out)  # Resizing non-empty out: TORCH_WARN


def test_unsloth_zoo_installs_no_global_filter_for_torch_op_warnings():
    import unsloth_zoo  # noqa: F401
    for action, message, category, module, _ in warnings.filters:
        pattern = getattr(module, "pattern", module) or ""
        assert not (action == "error" and issubclass(UserWarning, category) and not pattern), warnings.filters
        if action == "ignore" and issubclass(UserWarning, category) and not getattr(message, "pattern", message):
            assert not pattern or not __import__("re").match(pattern, "torch._ops"), (action, category, pattern)


def test_op_warning_reaches_python_and_does_not_raise():
    import unsloth_zoo  # noqa: F401
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        _op_warning()
    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    if (major, minor) >= (2, 15):
        assert any("resized" in str(w.message) for w in caught), [str(w.message) for w in caught]
