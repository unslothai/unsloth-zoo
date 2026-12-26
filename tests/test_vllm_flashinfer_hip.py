# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from unittest import mock

from unsloth_zoo import vllm_utils


def test_hip_clears_forced_flashinfer_even_when_package_absent():
    env = {"VLLM_ATTENTION_BACKEND": "FLASHINFER", "VLLM_USE_FLASHINFER_SAMPLER": "1"}
    with mock.patch.object(vllm_utils, "is_hip", return_value=True), \
         mock.patch("importlib.util.find_spec", return_value=None), \
         mock.patch.dict(vllm_utils.os.environ, env, clear=False):
        handled = vllm_utils._clear_flashinfer_env_on_hip()
        assert handled is True
        assert "VLLM_ATTENTION_BACKEND" not in vllm_utils.os.environ
        assert "VLLM_USE_FLASHINFER_SAMPLER" not in vllm_utils.os.environ


def test_non_hip_leaves_env_untouched_and_returns_false():
    env = {"VLLM_ATTENTION_BACKEND": "FLASHINFER"}
    with mock.patch.object(vllm_utils, "is_hip", return_value=False), \
         mock.patch.dict(vllm_utils.os.environ, env, clear=False):
        handled = vllm_utils._clear_flashinfer_env_on_hip()
        assert handled is False
        assert vllm_utils.os.environ.get("VLLM_ATTENTION_BACKEND") == "FLASHINFER"


def test_hip_without_forced_env_is_a_noop_but_still_handled():
    with mock.patch.object(vllm_utils, "is_hip", return_value=True), \
         mock.patch("importlib.util.find_spec", return_value=None), \
         mock.patch.dict(vllm_utils.os.environ, {}, clear=False):
        vllm_utils.os.environ.pop("VLLM_ATTENTION_BACKEND", None)
        vllm_utils.os.environ.pop("VLLM_USE_FLASHINFER_SAMPLER", None)
        handled = vllm_utils._clear_flashinfer_env_on_hip()
        assert handled is True
