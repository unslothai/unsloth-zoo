# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ast
import inspect
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COMPILER = ROOT / "unsloth_zoo" / "compiler.py"
SRC = COMPILER.read_text(encoding="utf-8")


def _require_index(anchor: str, what: str) -> int:
    i = SRC.find(anchor)
    assert i != -1, (
        f"{what}: no `{anchor}` in compiler.py. Either the guard is gone, or "
        f"it was renamed and this anchor needs to follow it.")
    return i


def _guard_region() -> str:
    i = _require_index(
        "full_source = inspect.getsource(modeling_file)",
        "the modeling-file guard")
    return SRC[max(0, i - 400):i + 2200]


def _caught_names(handler) -> set:
    node = handler.type
    if node is None:
        return set()
    parts = node.elts if isinstance(node, ast.Tuple) else [node]
    return {ast.unparse(part) for part in parts}


def _catches(caught: set, name: str) -> bool:
    """Only resolvable spellings match: compiler.py imports tokenize, not TokenError."""
    if name in caught:
        return True
    bare = name.rsplit(".", 1)[-1]
    return bare in caught and re.search(
        rf"^from [\w.]+ import [^\n]*\b{bare}\b", SRC, re.M
    ) is not None


def _getsource_guards(call: str) -> list:
    matching = [
        node for node in ast.walk(ast.parse(SRC))
        if isinstance(node, ast.Try)
        and any(call in ast.unparse(stmt) for stmt in node.body)
    ]
    return [
        set().union(set(), *(_caught_names(h) for h in node.handlers))
        for node in matching
        if not any(
            other is not node and any(d is other for d in ast.walk(node))
            for other in matching
        )
    ]


def test_getsource_is_wrapped():
    region = _guard_region()
    assert "try:" in region
    assert "full_source = inspect.getsource(modeling_file)" in region


def test_it_catches_what_getsource_actually_raises():
    guards = _getsource_guards("inspect.getsource(modeling_file)")
    assert guards, "the modeling-file getsource is no longer inside a try"
    for caught in guards:
        assert _catches(caught, "OSError") and _catches(caught, "TypeError"), (
            f"the modeling-file guard stopped catching one of them: {sorted(caught)}")
    # getblock's TokenError subclasses Exception directly (#1149).
    assert any(_catches(caught, "tokenize.TokenError") for caught in guards)


def test_the_real_exception_type_is_oserror():
    with pytest.raises((OSError, TypeError)):
        inspect.getsource(sys)


def test_it_returns_rather_than_continuing_with_empty_source():
    window = _guard_region()
    assert "\n        return\n" in window, (
        "the handler must return, not fall through to the source-based logic")
    assert 'full_source = ""' not in window, (
        "an empty full_source silently flips `not in` checks to True")


def test_it_warns_so_the_slowdown_is_not_silent():
    assert "logger.warning" in _guard_region()


def test_the_logger_name_exists_in_this_module():
    import unsloth_zoo.compiler as C
    assert hasattr(C, "logger")


def test_the_warning_says_the_model_still_works():
    window = _guard_region()
    assert "still works" in window, (
        "a warning during model load must say whether it is fatal")


def test_lora_patching_happens_before_the_guard():
    """The early return is acceptable only because LoRA forwards are patched before this guard."""
    lora = _require_index(
        "patch_lora_forwards(torch_compile_options)", "the LoRA forward patch")
    guard = _require_index(
        "full_source = inspect.getsource(modeling_file)", "the modeling-file guard")
    assert lora < guard


def test_the_patched_marker_is_set_before_the_guard():
    marker = _require_index(
        "modeling_file.__UNSLOTH_PATCHED__ = True", "the patched marker")
    guard = _require_index(
        "full_source = inspect.getsource(modeling_file)", "the modeling-file guard")
    assert marker < guard, (
        "an early return must not leave the module looking unpatched, or a "
        "later pass would try again and fail again")


def test_the_module_still_parses():
    ast.parse(SRC)


def test_a_bare_return_is_the_functions_contract():
    tree = ast.parse(SRC)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef)
              and n.name == "unsloth_compile_transformers")
    returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
    assert returns, "expected early returns in this function"
    assert any(r.value is None for r in returns)


def _nn_forward_read() -> tuple:
    found = []
    for node in ast.walk(ast.parse(SRC)):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not (isinstance(target, ast.Name) and target.id == "source"):
            continue
        call = node.value
        if not (isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "rstrip"):
            continue
        inner = call.func.value
        if not (isinstance(inner, ast.Call)
                and ast.unparse(inner.func) == "inspect.getsource"
                and len(inner.args) == 1
                and isinstance(inner.args[0], ast.Name)):
            continue
        found.append((inner.args[0].id, ast.unparse(node)))

    assert found, (
        "no `source = inspect.getsource(<name>).rstrip()` in compiler.py at "
        "all. The torch.nn forward patch loop no longer reads the forward's "
        "source the way every test below assumes.")
    assert len({name for name, _ in found}) == 1, (
        f"several forward-source reads with different operands: {sorted(found)}. "
        "These tests assume one site and would guard an arbitrary one of them.")
    return found[0]


NN_FORWARD_NAME, NN_FORWARD_READ = _nn_forward_read()
NN_FORWARD_GETSOURCE = f"inspect.getsource({NN_FORWARD_NAME})"


def _nn_patch_region() -> str:
    i = _require_index(NN_FORWARD_READ, "the torch.nn forward patch loop")
    return SRC[max(0, i - 1600):i + 1400]


def test_the_forward_source_is_read_from_the_pinned_original():
    if NN_FORWARD_NAME == "function":
        pytest.skip("read directly off `function.forward`, nothing to pin")
    pin = f"{NN_FORWARD_NAME} = function.forward"
    i = _require_index(pin, "the pristine-forward pin")
    read = _require_index(NN_FORWARD_READ, "the forward source read")
    assert i < read, (
        f"`{pin}` must precede `{NN_FORWARD_READ}`, or the loop is not reading "
        "the forward it pinned")


def test_the_nn_forward_patch_loop_is_guarded():
    """Unreadable torch.nn forward can raise OSError after another model loads in the same process."""
    guards = _getsource_guards(NN_FORWARD_GETSOURCE)
    assert guards, f"`{NN_FORWARD_GETSOURCE}` is no longer inside a try"
    for caught in guards:
        assert _catches(caught, "OSError") and _catches(caught, "TypeError"), (
            f"the forward guard stopped catching one of them: {sorted(caught)}")
    assert any(_catches(caught, "tokenize.TokenError") for caught in guards)


def test_an_unreadable_forward_is_skipped_not_fatal():
    tree = ast.parse(SRC)
    target = NN_FORWARD_READ
    handlers = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try) or len(node.body) != 1:
            continue
        try:
            body_src = ast.unparse(node.body[0])
        except Exception:
            continue
        if body_src.replace(" ", "") == target.replace(" ", ""):
            handlers.extend(node.handlers)
    assert handlers, f"no try/except whose body is exactly `{target}`"
    for h in handlers:
        body = list(ast.walk(ast.Module(body=h.body, type_ignores=[])))
        assert any(isinstance(n, ast.Continue) for n in body), (
            "the handler must `continue` to the next module")
        assert not any(isinstance(n, ast.Raise) for n in body), (
            "raising here abandons every remaining module too")


def test_the_compiler_config_check_is_kept():
    region = _nn_patch_region()
    assert 'hasattr(function.forward, "get_compiler_config")' in region


def test_both_getsource_guards_are_present():
    sites = {"inspect.getsource(modeling_file)", NN_FORWARD_GETSOURCE}
    for call in sites:
        guards = _getsource_guards(call)
        assert guards and all(
            _catches(c, "OSError") and _catches(c, "TypeError") for c in guards
        ), (
            f"{call} is unguarded, so an unreadable source is fatal again")



def _break_getsource(monkeypatch, module):
    import linecache

    path = inspect.getfile(module)
    real = inspect.getfile

    def broken(obj):
        found = real(obj)
        if found == path:
            raise OSError("could not get source code")
        return found

    monkeypatch.setattr(inspect, "getfile", broken)
    linecache.checkcache(path)


@pytest.fixture
def unreadable_llama(monkeypatch):
    import transformers.models.llama.modeling_llama as modeling

    _break_getsource(monkeypatch, modeling)
    # Restore both: __UNSLOTH_PATCHED__ alone reports done yet declines; supports_sdpa leaks.
    _MISSING = object()
    saved = {name: getattr(modeling, name, _MISSING)
             for name in ("__UNSLOTH_PATCHED__", "__UNSLOTH_SUPPORTS_SDPA__")}
    for name in saved:
        if saved[name] is not _MISSING:
            delattr(modeling, name)
    yield modeling
    for name, value in saved.items():
        if hasattr(modeling, name):
            delattr(modeling, name)
        if value is not _MISSING:
            setattr(modeling, name, value)


def test_sdpa_is_reported_unsupported(unreadable_llama):
    from unsloth_zoo import compiler

    supports_sdpa = [True]
    compiler.unsloth_compile_transformers(
        "llama", disable = True, compile_torch_modules = False,
        supports_sdpa = supports_sdpa,
    )
    assert supports_sdpa == [False]


def test_the_answer_survives_a_second_call(unreadable_llama):
    from unsloth_zoo import compiler

    compiler.unsloth_compile_transformers(
        "llama", disable = True, compile_torch_modules = False,
        supports_sdpa = [True],
    )
    again = [True]
    compiler.unsloth_compile_transformers(
        "llama", disable = True, compile_torch_modules = False,
        supports_sdpa = again,
    )
    assert again == [False]


def test_a_supports_sdpa_of_none_is_still_allowed(unreadable_llama):
    from unsloth_zoo import compiler

    compiler.unsloth_compile_transformers(
        "llama", disable = True, compile_torch_modules = False,
    )


def test_the_torch_dtype_patches_still_run():
    tree = ast.parse(SRC)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef)
              and n.name == "unsloth_compile_transformers")
    for node in ast.walk(fn):
        if not isinstance(node, ast.Try):
            continue
        if "inspect.getsource(modeling_file)" not in ast.unparse(node.body[0]):
            continue
        handler = ast.unparse(node.handlers[0])
        assert "_patch_torch_dtype_modules" in handler
        return
    pytest.fail("no try whose body reads the modeling file source")


def test_gradient_accumulation_needs_that_same_source():
    """patch_gradient_accumulation also gives up on unreadable source, so early return loses nothing there."""
    import transformers.models.llama.modeling_llama as modeling
    from unsloth_zoo.compiler import patch_gradient_accumulation

    with pytest.MonkeyPatch.context() as monkeypatch:
        _break_getsource(monkeypatch, modeling)
        patched = [
            name for name in dir(modeling)
            if isinstance(getattr(modeling, name, None), type)
            and patch_gradient_accumulation(modeling, name) is not None
        ]
    assert patched == []


class _Weighted:
    def __init__(self, dtype):
        import torch

        self.weight = torch.zeros(1, dtype = dtype)


def _run(is_conv, disable, input_dtype, weight_dtype):
    import torch

    from unsloth_zoo.compiler import _dtype_safe_forward

    seen = {}

    def original(self, x, *args, **kwargs):
        seen["dtype"] = x.dtype
        return x.to(torch.float32)

    forward = _dtype_safe_forward(original, is_conv, disable)
    out = forward(_Weighted(weight_dtype), torch.zeros(2, dtype = input_dtype))
    return seen["dtype"], out.dtype


def test_a_conv_input_is_cast_to_the_weight_dtype():
    import torch

    saw, got = _run(True, False, torch.float16, torch.bfloat16)
    assert saw == torch.bfloat16, "eager F.conv1d crashes on mismatched dtypes"
    assert got == torch.float16, "the caller must get its own dtype back"


def test_an_eager_norm_input_is_cast_too():
    import torch

    saw, got = _run(False, True, torch.bfloat16, torch.float32)
    assert (saw, got) == (torch.float32, torch.bfloat16)


def test_a_compiled_norm_input_is_left_alone():
    """Casting the compiled norm input too would change batched numerics."""
    import torch

    saw, got = _run(False, False, torch.bfloat16, torch.float32)
    assert (saw, got) == (torch.bfloat16, torch.bfloat16)


def test_an_affineless_norm_has_no_weight_to_match():
    import torch

    from unsloth_zoo.compiler import _dtype_safe_forward

    class _NoWeight:
        weight = None

    forward = _dtype_safe_forward(lambda self, x: x.to(torch.float32), False, True)
    assert forward(_NoWeight(), torch.zeros(2, dtype = torch.bfloat16)).dtype \
        == torch.bfloat16


def test_the_wrapper_is_marked_so_it_is_not_wrapped_twice():
    from unsloth_zoo.compiler import _dtype_safe_forward

    assert _dtype_safe_forward(lambda self, x: x, True, False).__unsloth_dtype_wrapped__
    assert 'getattr(function.forward, "__unsloth_dtype_wrapped__", False)' in SRC


def test_the_unreadable_forward_is_wrapped_rather_than_dropped():
    region = _nn_patch_region()
    assert "_dtype_safe_forward(" in region


def test_the_tensor_may_arrive_by_keyword():
    """Keep RMSNorm's x name: keyword calls like rms_norm(x = t) raise TypeError."""
    import torch

    from unsloth_zoo.compiler import _dtype_safe_forward

    def original(self, x):
        return x.to(torch.float32)

    forward = _dtype_safe_forward(original, False, False)
    assert forward(_Weighted(torch.float32),
                   x = torch.zeros(2, dtype = torch.bfloat16)).dtype \
        == torch.bfloat16


def test_a_call_it_cannot_read_is_passed_straight_through():
    import torch

    from unsloth_zoo.compiler import _dtype_safe_forward

    seen = {}

    def original(self, **kwargs):
        seen.update(kwargs)
        return torch.zeros(1)

    forward = _dtype_safe_forward(original, False, False)
    forward(_Weighted(torch.float32), other = 1)
    assert seen == {"other": 1}


def test_the_wrapper_records_the_compile_mode_it_was_built_for():
    from unsloth_zoo.compiler import _dtype_safe_forward

    def original(self, x):
        return x

    for disable in (True, False):
        forward = _dtype_safe_forward(original, False, disable)
        assert forward.__unsloth_dtype_disable__ is disable
        assert forward.__unsloth_dtype_original__ is original


def test_a_rebuild_wraps_the_original_not_the_wrapper():
    from unsloth_zoo.compiler import _dtype_safe_forward

    def original(self, x):
        return x

    once = _dtype_safe_forward(original, False, True)
    twice = _dtype_safe_forward(once.__unsloth_dtype_original__, False, False)
    assert twice.__unsloth_dtype_original__ is original


def test_the_loop_rebuilds_on_a_mode_change():
    region = _nn_patch_region()
    i = _require_index(
        '__unsloth_dtype_wrapped__", False)', "the already-wrapped check")
    window = SRC[i:i + 800]
    assert "__unsloth_dtype_disable__" in window, (
        "a wrapper built for the other compile mode must not be reused")
    assert "__unsloth_dtype_original__" in window, (
        "rebuild from the original, or the wrappers stack")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
