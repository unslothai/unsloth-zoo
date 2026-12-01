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

"""Standby sleep passes mode="keep" only on vLLM 0.31 with routed-expert capture (R3) on and a sleep taking a mode.
The fake LLM mirrors 0.31's reset_prefix_cache guard (removed in 0.32 by vllm#59060)."""

from __future__ import annotations

import types

import pytest


@pytest.fixture(scope="module")
def vllm_utils():
    try:
        import unsloth_zoo.vllm_utils as m
    except Exception as e:
        pytest.skip(reason = f"unsloth_zoo.vllm_utils needs an accelerator to import: {e}")
    return m


def _make_fake_vllm(calls, *, aux_enabled, has_aux_config = True, takes_mode = True):
    aux = types.SimpleNamespace(enabled = aux_enabled)
    vllm_config = types.SimpleNamespace(aux_output_config = aux) if has_aux_config else types.SimpleNamespace()

    class Engine:
        def __init__(self):
            self.vllm_config = vllm_config

    class LLM:
        def __init__(self):
            self.llm_engine = Engine()

    if takes_mode:
        def sleep(self, level = 1, mode = "abort"):
            calls.append(("sleep", level, mode))
            if aux_enabled and mode != "keep":
                raise RuntimeError(
                    "AuxOutput Connector only supports resetting running requests after pause(mode='keep')."
                )
    else:
        def sleep(self, level = 1):
            calls.append(("sleep", level, None))
    LLM.sleep = sleep
    return types.SimpleNamespace(LLM = LLM)


def _install(vllm_utils, monkeypatch, fake, vllm_version = (0, 31)):
    import unsloth_zoo.routing_replay as rr
    monkeypatch.setattr(rr, "_vllm_at_least", lambda major, minor: vllm_version >= (major, minor))
    monkeypatch.setattr(vllm_utils, "vllm", fake, raising = False)
    monkeypatch.setattr(vllm_utils.gc, "collect", lambda *a, **k: None)
    vllm_utils.patch_vllm_reset_caches_on_sleep()


@pytest.mark.parametrize("call", ["positional", "keyword"])
def test_r3_sleep_uses_keep_mode(vllm_utils, monkeypatch, call):
    calls = []
    fake = _make_fake_vllm(calls, aux_enabled = True)
    _install(vllm_utils, monkeypatch, fake)
    llm = fake.LLM()
    llm.sleep(1) if call == "positional" else llm.sleep(level = 2)
    assert calls == [("sleep", 1 if call == "positional" else 2, "keep")]


def test_kill_switch_restores_vllm_default(vllm_utils, monkeypatch):
    calls = []
    fake = _make_fake_vllm(calls, aux_enabled = True)
    _install(vllm_utils, monkeypatch, fake)
    monkeypatch.setenv("UNSLOTH_VLLM_SLEEP_KEEP_MODE", "0")
    with pytest.raises(RuntimeError, match = "mode='keep'"):
        fake.LLM().sleep(1)


def test_explicit_mode_is_kept(vllm_utils, monkeypatch):
    calls = []
    fake = _make_fake_vllm(calls, aux_enabled = False)
    _install(vllm_utils, monkeypatch, fake)
    fake.LLM().sleep(1, mode = "abort")
    fake.LLM().sleep(1, "abort")
    assert calls == [("sleep", 1, "abort"), ("sleep", 1, "abort")]


@pytest.mark.parametrize(
    "kw",
    [
        dict(aux_enabled = False),                           # R3 off: vLLM's default stays
        dict(aux_enabled = False, has_aux_config = False),   # vLLM < 0.31: no aux_output_config
        dict(aux_enabled = True, takes_mode = False),        # sleep without a mode argument (vLLM < 0.20)
    ],
)
def test_no_mode_injected_otherwise(vllm_utils, monkeypatch, kw):
    calls = []
    fake = _make_fake_vllm(calls, **kw)
    _install(vllm_utils, monkeypatch, fake)
    fake.LLM().sleep(1)
    assert calls == [("sleep", 1, "abort" if kw.get("takes_mode", True) else None)]


def test_vllm_0_32_keeps_default(vllm_utils, monkeypatch):
    calls = []
    fake = _make_fake_vllm(calls, aux_enabled = False)
    _install(vllm_utils, monkeypatch, fake, vllm_version = (0, 32))
    llm = fake.LLM()
    llm.llm_engine.vllm_config.aux_output_config.enabled = True
    llm.sleep(1)
    assert calls == [("sleep", 1, "abort")]
