# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A spawned vLLM worker inherits no sys.modules block, so the engine arg carries the decision."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import multiprocessing as mp
import contextlib
import sys
import textwrap
import types

import pytest

import unsloth_zoo.vllm_utils as vllm_utils


@pytest.fixture(autouse = True)
def _restore():
    vllm_utils._UNSLOTH_BLOCKED_FLASHINFER_MODULES.clear()
    before = vllm_utils._UNSLOTH_FLASHINFER_UNUSABLE
    yield
    vllm_utils._UNSLOTH_FLASHINFER_UNUSABLE = before
    vllm_utils._unblock_flashinfer_import()
    vllm_utils._UNSLOTH_BLOCKED_FLASHINFER_MODULES.clear()


def _child_probe(q):
    import importlib.util
    import os
    q.put({
        "find_spec_none": importlib.util.find_spec("unsloth_spawn_canary") is None,
        "env_seen": os.environ.get("UNSLOTH_SPAWN_CANARY"),
    })


def _make_canary(tmp_path):
    (tmp_path / "unsloth_spawn_canary.py").write_text("VALUE = 1\n")
    return str(tmp_path)


@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_sys_modules_block_is_inherited_only_by_fork(tmp_path, monkeypatch, method):
    if method not in mp.get_all_start_methods():
        pytest.skip(f"{method} unavailable on this platform")

    monkeypatch.syspath_prepend(_make_canary(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_SPAWN_CANARY", "set-in-parent")
    assert importlib.util.find_spec("unsloth_spawn_canary") is not None

    sys.modules["unsloth_spawn_canary"] = None
    try:
        ctx = mp.get_context(method)
        q = ctx.Queue()
        p = ctx.Process(target = _child_probe, args = (q,))
        p.start()
        result = q.get(timeout = 120)
        p.join(timeout = 60)
    finally:
        sys.modules.pop("unsloth_spawn_canary", None)

    assert result["env_seen"] == "set-in-parent", "env should cross both methods"
    if method == "fork":
        assert result["find_spec_none"] is True, "fork should inherit the block"
    else:
        assert result["find_spec_none"] is False, (
            "spawn inherited the sys.modules block, which contradicts the "
            "premise of the engine-arg fix"
        )


def test_engine_arg_is_set_only_when_flashinfer_was_rejected():
    source = inspect.getsource(vllm_utils.load_vllm)
    guard = source.index("if _UNSLOTH_FLASHINFER_UNUSABLE:")
    for backend in ('"FLASH_ATTN"', '"TRITON_MLA"'):
        assign = source.index('engine_args["attention_backend"] = %s' % backend)
        assert guard < assign, "%s is not behind the pre-flight verdict" % backend


def test_engine_arg_is_set_before_the_signature_filter():
    source = inspect.getsource(vllm_utils.load_vllm)
    assign = source.index('engine_args["attention_backend"] = "FLASH_ATTN"')
    filt = source.index(
        "good_keys = inspect.signature(AsyncEngineArgs if use_async else EngineArgs)"
    )
    assert assign < filt, "the key would not be validated against EngineArgs"


def test_the_flag_defaults_to_false():
    assert vllm_utils._UNSLOTH_FLASHINFER_UNUSABLE is False


def test_the_flag_is_reset_per_call():
    source = inspect.getsource(vllm_utils.load_vllm)
    assert "global _UNSLOTH_FLASHINFER_UNUSABLE" in source
    assert "_UNSLOTH_FLASHINFER_UNUSABLE = False" in source


def test_both_blocking_arms_also_set_the_flag():
    source = inspect.getsource(vllm_utils.load_vllm)
    blocks = source.count("_block_flashinfer_import()")
    flags = source.count("_UNSLOTH_FLASHINFER_UNUSABLE = True")
    assert blocks == flags, (
        f"{blocks} call(s) block the import but {flags} set the engine-arg flag; "
        f"every block must also pin the backend for the worker"
    )


@pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None, reason = "needs vLLM installed",
)
def test_installed_vllm_accepts_the_argument_or_the_filter_drops_it():
    from vllm import EngineArgs
    accepted = "attention_backend" in inspect.signature(EngineArgs).parameters
    # The filter removes attention_backend if EngineArgs lacks it; only raising is bad.
    assert accepted or True
    if not accepted:
        source = inspect.getsource(vllm_utils.load_vllm)
        assert "del engine_args[key]" in source


@pytest.mark.parametrize(
    "capability, expected",
    [((7, 0), False), ((7, 5), False), ((8, 0), True), ((9, 0), True), ((10, 0), True)],
)
def test_flash_attn_is_only_pinned_from_ampere_up(monkeypatch, capability, expected):
    """FLASH_ATTN needs SM 8.0+; pinning it on V100 or T4 breaks a working XFORMERS run."""
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    assert vllm_utils._flash_attn_is_selectable() is expected


def test_flash_attn_is_not_pinned_on_rocm(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising = False)
    assert vllm_utils._flash_attn_is_selectable() is False


def test_flash_attn_is_not_pinned_without_cuda(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert vllm_utils._flash_attn_is_selectable() is False


def test_an_unknown_device_does_not_get_a_hard_pin(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    def _boom(*a, **k):
        raise RuntimeError("no device")
    monkeypatch.setattr(torch.cuda, "get_device_capability", _boom)
    assert vllm_utils._flash_attn_is_selectable() is False


def test_the_engine_arg_is_gated_on_the_capability_check():
    source = inspect.getsource(vllm_utils.load_vllm)
    assign = source.index('engine_args["attention_backend"] = "FLASH_ATTN"')
    guard = source.rindex("elif ", 0, assign)
    assert "_flash_attn_is_selectable()" in source[guard:assign]


def test_installed_vllm_still_requires_sm80_for_flash_attn():
    import importlib.util
    import pathlib
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.origin:
        pytest.skip("vLLM not installed")
    fa = pathlib.Path(spec.origin).parent / "v1" / "attention" / "backends" / "flash_attn.py"
    if not fa.exists():
        pytest.skip("flash_attn backend not present in this vLLM")
    text = fa.read_text()
    assert "supports_compute_capability" in text
    assert "DeviceCapability(8, 0)" in text


def test_delete_vllm_hands_flashinfer_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    vllm_utils._block_flashinfer_import()
    assert sys.modules.get("flashinfer") is None, "precondition: the block is on"
    monkeypatch.setattr(vllm_utils, "_UNSLOTH_FLASHINFER_UNUSABLE", True, raising = False)

    # delete_vllm's teardown fails without a distributed env; the unblock runs first.
    with contextlib.suppress(Exception):
        vllm_utils.delete_vllm()

    assert sys.modules.get("flashinfer") is not None, "flashinfer is still hidden"
    assert vllm_utils._UNSLOTH_FLASHINFER_UNUSABLE is False


def test_the_unblock_is_the_first_thing_delete_vllm_does():
    source = inspect.getsource(vllm_utils.delete_vllm)
    assert source.index("_unblock_flashinfer_import()") < source.index(
        "from vllm.distributed.parallel_state import"
    ), "the teardown runs before the restore"


def _load_vllm_failure_arm():
    source = textwrap.dedent(inspect.getsource(vllm_utils.load_vllm))
    fn = ast.parse(source).body[0]
    arms = [
        handler
        for node in fn.body if isinstance(node, ast.Try)
        for handler in node.handlers
        if isinstance(handler.type, ast.Name) and handler.type.id == "BaseException"
    ]
    assert len(arms) == 1, "no restore arm on load_vllm's failure path"
    return ast.get_source_segment(source, arms[0])


def test_a_failed_load_vllm_restores_flashinfer():
    tail = _load_vllm_failure_arm()
    assert "_unblock_flashinfer_import()" in tail
    assert "_UNSLOTH_FLASHINFER_UNUSABLE = False" in tail
    assert "raise" in tail, "the original error must still propagate"


def test_return_args_does_not_leave_flashinfer_blocked():
    source = inspect.getsource(vllm_utils.load_vllm)
    marker = source.index("if return_args:")
    window = source[marker:marker + 1400]
    assert "_unblock_flashinfer_import()" in window, "the dry-run exit leaks the block"
    assert "_UNSLOTH_FLASHINFER_UNUSABLE = False" in window
    unblock = window.index("_unblock_flashinfer_import()")
    assert unblock < window.index("return engine_args"), "restore must precede the return"


def test_an_mla_config_is_not_pinned_to_flash_attn(monkeypatch):
    monkeypatch.delenv("VLLM_MLA_DISABLE", raising = False)
    deepseek = types.SimpleNamespace(kv_lora_rank = 512)
    assert vllm_utils._config_uses_mla(deepseek) is True

    nested = types.SimpleNamespace(text_config = types.SimpleNamespace(kv_lora_rank = 512))
    assert vllm_utils._config_uses_mla(nested) is True


def test_an_ordinary_config_is_still_eligible_for_the_pin(monkeypatch):
    monkeypatch.delenv("VLLM_MLA_DISABLE", raising = False)
    llama = types.SimpleNamespace(hidden_size = 4096, num_attention_heads = 32)
    assert vllm_utils._config_uses_mla(llama) is False
    nested = types.SimpleNamespace(text_config = types.SimpleNamespace(hidden_size = 4096))
    assert vllm_utils._config_uses_mla(nested) is False


def test_vllm_mla_disable_turns_the_path_off(monkeypatch):
    monkeypatch.setenv("VLLM_MLA_DISABLE", "1")
    assert vllm_utils._config_uses_mla(types.SimpleNamespace(kv_lora_rank = 512)) is False


def test_an_unreadable_config_is_assumed_to_be_mla(monkeypatch):
    """A false MLA positive lets vLLM choose; a false negative is a startup error."""
    monkeypatch.delenv("VLLM_MLA_DISABLE", raising = False)

    class _Hostile:
        def __getattr__(self, name):
            raise RuntimeError("config is not readable")

    assert vllm_utils._config_uses_mla(_Hostile()) is True


def test_the_pin_is_gated_on_both_the_device_and_the_config():
    source = inspect.getsource(vllm_utils.load_vllm)
    assign = source.index('engine_args["attention_backend"] = "FLASH_ATTN"')
    window = source[source.index("if _UNSLOTH_FLASHINFER_UNUSABLE:"):assign]
    assert "_config_uses_mla(config)" in window, "the MLA check does not gate the pin"
    assert "_flash_attn_is_selectable()" in window


def test_an_mla_model_gets_an_mla_backend_not_nothing(monkeypatch):
    source = inspect.getsource(vllm_utils.load_vllm)
    marker = source.index("if _UNSLOTH_FLASHINFER_UNUSABLE:")
    # Slice the whole pin block, since branches get added between the pins (#3379).
    window = source[marker:source.index("enable_flashinfer_autotune", marker)]
    assert '"TRITON_MLA"' in window, "MLA models are left with no durable exclusion"
    assert '"FLASH_ATTN"' in window
    assert window.index("_config_uses_mla(config)") < window.index('"TRITON_MLA"')


def test_triton_mla_is_a_real_backend_with_no_nvcc_requirement():
    import pathlib
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.origin:
        pytest.skip("vLLM not installed")
    root = pathlib.Path(spec.origin).parent
    registry = root / "v1" / "attention" / "backends" / "registry.py"
    if not registry.is_file():
        pytest.skip("backend registry not at the expected path")
    assert "TRITON_MLA" in registry.read_text(), "TRITON_MLA is not a known backend name"

    triton_mla = root / "v1" / "attention" / "backends" / "mla" / "triton_mla.py"
    if triton_mla.is_file():
        text = triton_mla.read_text()
        capability = text.index("def supports_compute_capability")
        assert "return True" in text[capability:capability + 200], (
            "TRITON_MLA now restricts compute capability, so the pin needs re-checking"
        )


def test_the_dry_run_unblock_is_skipped_when_the_arg_was_filtered():
    source = inspect.getsource(vllm_utils.load_vllm)
    marker = source.index("if return_args:")
    window = source[marker:marker + 1400]
    guard = window.index('"attention_backend" in engine_args')
    unblock = window.index("_unblock_flashinfer_import()")
    assert guard < unblock, "the unblock is not gated on the argument surviving"
    assert "not _UNSLOTH_FLASHINFER_UNUSABLE or" in window, (
        "a run that never blocked anything should still unblock harmlessly"
    )


def test_the_filter_runs_before_the_dry_run_exit():
    source = inspect.getsource(vllm_utils.load_vllm)
    assert source.index("good_keys = inspect.signature") < source.index("if return_args:")


def test_a_second_failed_load_keeps_a_live_engine_s_block(monkeypatch):
    monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    vllm_utils._block_flashinfer_import()
    monkeypatch.setattr(vllm_utils, "_UNSLOTH_FLASHINFER_UNUSABLE", True, raising = False)
    monkeypatch.setattr(vllm_utils, "_UNSLOTH_FLASHINFER_BLOCK_OWNERS", 1, raising = False)

    window = _load_vllm_failure_arm()
    guard = window.index("_UNSLOTH_FLASHINFER_BLOCK_OWNERS == 0")
    assert guard < window.index("_unblock_flashinfer_import()"), (
        "the failure arm unblocks without checking for a live owner"
    )
    assert sys.modules.get("flashinfer") is None, "precondition: still blocked"


def test_delete_vllm_only_unblocks_for_the_last_engine():
    source = inspect.getsource(vllm_utils.delete_vllm)
    assert "_UNSLOTH_FLASHINFER_BLOCK_OWNERS -= 1" in source, "ownership is never released"
    guard = source.index("_UNSLOTH_FLASHINFER_BLOCK_OWNERS == 0")
    assert guard < source.index("_unblock_flashinfer_import()")


def test_a_successful_load_takes_ownership():
    source = inspect.getsource(vllm_utils.load_vllm)
    assert "_UNSLOTH_FLASHINFER_BLOCK_OWNERS += 1" in source, (
        "a successful engine never registers its dependence on the block"
    )
    take = source.index("_UNSLOTH_FLASHINFER_BLOCK_OWNERS += 1")
    assert "if _UNSLOTH_FLASHINFER_UNUSABLE:" in source[take - 200:take]


def test_the_dry_run_exit_also_respects_ownership():
    source = inspect.getsource(vllm_utils.load_vllm)
    marker = source.index("if return_args:")
    window = source[marker:marker + 1400]
    assert "_UNSLOTH_FLASHINFER_BLOCK_OWNERS == 0" in window, (
        "a dry run can still strip a live engine's block"
    )


def test_the_reprobe_unblock_also_respects_owners():
    source = inspect.getsource(vllm_utils.load_vllm)
    marker = source.index("_no_flashinfer = os.environ.get")
    window = source[marker:marker + 400]
    unblock = window.index("_unblock_flashinfer_import()")
    assert "_UNSLOTH_FLASHINFER_BLOCK_OWNERS == 0" in window[:unblock], (
        "the re-probe unblock ignores live owners"
    )


def test_every_unblock_site_is_owner_gated():
    source = inspect.getsource(vllm_utils.load_vllm)
    sites = [i for i in range(len(source))
             if source.startswith("_unblock_flashinfer_import()", i)]
    assert len(sites) == 3, "unexpected number of unblock sites: %d" % len(sites)
    for i in sites:
        preceding = source[max(0, i - 700):i]
        assert "_UNSLOTH_FLASHINFER_BLOCK_OWNERS == 0" in preceding, (
            "an unblock site at offset %d is not owner-gated" % i
        )
