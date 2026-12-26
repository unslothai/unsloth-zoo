# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest


@pytest.fixture(autouse=True, scope="module")
def _install_shim():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


def _normalize(name):
    from unsloth_zoo.mlx.trainer import _normalize_mlx_optimizer_name
    return _normalize_mlx_optimizer_name(name)


@pytest.mark.parametrize("name", ["adamw_8bit", "adam_8bit"])
def test_8bit_names_reach_the_quantized_path(name):
    assert _normalize(name) == name, (
        f"{name} was collapsed to {_normalize(name)!r}; the 8-bit request is being "
        "silently downgraded to full-precision optimizer state"
    )


@pytest.mark.parametrize("name", [
    "paged_adamw_8bit",
    "adamw_bnb_8bit",
    "paged_adamw_32bit",
    "adamw_torch",
    "adamw_hf",
])
def test_paged_and_bnb_names_still_collapse(name):
    """Collapsed on purpose though MLX has no CPU offload or bnb."""
    assert _normalize(name) == "adamw"


@pytest.mark.parametrize("name,expected", [("adamw", "adamw"), ("adam", "adam"), ("sgd", "sgd")])
def test_plain_names_unchanged(name, expected):
    assert _normalize(name) == expected


def test_unsupported_name_still_raises():
    with pytest.raises(ValueError, match="Unsupported MLX optimizer"):
        _normalize("definitely_not_an_optimizer")


def test_8bit_names_are_advertised_as_supported():
    from unsloth_zoo.mlx.trainer import SUPPORTED_MLX_OPTIMIZERS
    assert "adamw_8bit" in SUPPORTED_MLX_OPTIMIZERS
    assert "adam_8bit" in SUPPORTED_MLX_OPTIMIZERS


def test_description_names_the_one_thing_the_name_does_not():
    """bitsandbytes' adamw_8bit quantizes both moments; ours only the first."""
    from unsloth_zoo.mlx.optimizers_quantized import describe_quantized_optimizer
    message = describe_quantized_optimizer("adamw_8bit")

    assert "adamw_8bit" in message
    assert "first moment" in message
    assert "group_size=64" in message
    assert "second moment is unquantized" in message
    assert "2-D" not in message
    assert "\n" not in message
    assert len(message) <= 120, f"routing line grew to {len(message)} chars: {message}"


def test_the_routing_line_is_printed_once_per_process(capsys):
    from unsloth_zoo.mlx import optimizers_quantized as oq

    oq._ANNOUNCED.discard("adamw_8bit")
    assert oq.announce_quantized_optimizer("adamw_8bit") is True
    first = capsys.readouterr().out
    assert first.count("Unsloth:") == 1

    for _ in range(3):
        assert oq.announce_quantized_optimizer("adamw_8bit") is False
    assert capsys.readouterr().out == ""


def test_non_main_processes_stay_quiet(capsys):
    from unsloth_zoo.mlx import optimizers_quantized as oq

    oq._ANNOUNCED.discard("adam_8bit")
    assert oq.announce_quantized_optimizer("adam_8bit", enabled=False) is False
    assert capsys.readouterr().out == ""
    assert "adam_8bit" not in oq._ANNOUNCED, "a silenced rank must not consume the slot"
