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

"""CPU-only so they run on macOS and Windows; the GPU twin is test_offloaded_checkpoint_rng.py."""
import functools
import inspect

import pytest
import torch


@pytest.fixture
def gc_module(monkeypatch):
    """MINIMUM_SIZE above every tensor keeps the offload branch off."""
    from unsloth_zoo import gradient_checkpointing as module
    for name, value in (
        ("FIRST_PASS", False), ("LAST_GC_INDEX", 0), ("CURRENT_GC_INDEX", 0),
        ("MINIMUM_SIZE", 1 << 40), ("CPU_INDEX", 0),
        ("CPU_BUFFERS", [torch.empty(0)]), ("BACKWARD_PASS", False),
        ("USE_DOUBLE_BUFFER", False), ("GPU_BUFFERS", []), ("GPU_BUFFERS_B", None),
    ):
        monkeypatch.setattr(module, name, value, raising = False)
    return module


def pristine():
    return getattr(
        torch.utils.checkpoint, "_unsloth_pristine_checkpoint",
        torch.utils.checkpoint.checkpoint,
    )


def test_apply_receives_preserve_in_slot_two_and_untouched_args(gc_module, monkeypatch):
    """Pre-fix: apply(function, *args) put the first activation in slot 2."""
    recorded = {}
    real_apply = gc_module.UnslothCheckpointFunction.apply

    def spy(function, *rest):
        recorded["preserve"] = rest[0]
        recorded["args"]     = rest[1:]
        return real_apply(function, *rest)
    monkeypatch.setattr(gc_module.UnslothCheckpointFunction, "apply", staticmethod(spy))

    a = torch.randn(2, 4, requires_grad = True)
    b = torch.randn(2, 4, requires_grad = True)
    c = torch.randn(2, 4)                       # frozen, still must arrive
    gc_module.unsloth_offloaded_gradient_checkpoint(
        lambda x, y, z: x + y + z, a, b, c, use_reentrant = True,
    )

    assert recorded["preserve"] is True, "default preserve_rng_state must be True"
    assert len(recorded["args"]) == 3
    for got, want in zip(recorded["args"], (a, b, c)):
        assert got is want, "activations must arrive unchanged and in order"


@pytest.mark.parametrize("flag", [True, False])
def test_explicit_preserve_flag_is_forwarded_verbatim(gc_module, monkeypatch, flag):
    seen = {}
    real_apply = gc_module.UnslothCheckpointFunction.apply

    def spy(function, preserve, *args):
        seen["preserve"] = preserve
        return real_apply(function, preserve, *args)
    monkeypatch.setattr(gc_module.UnslothCheckpointFunction, "apply", staticmethod(spy))

    x = torch.randn(2, 4, requires_grad = True)
    gc_module.unsloth_offloaded_gradient_checkpoint(
        lambda t: t * 2, x, use_reentrant = True, preserve_rng_state = flag,
    )
    assert seen["preserve"] is flag


def test_backward_returns_one_gradient_per_input(gc_module):
    """backward returns (None, None) + grads; a slot mismatch raises here."""
    tensors = [torch.randn(3, 5, requires_grad = True) for _ in range(4)]
    out = gc_module.unsloth_offloaded_gradient_checkpoint(
        lambda *t: sum(t), *tensors, use_reentrant = True,
    )
    out.sum().backward()
    for i, t in enumerate(tensors):
        assert t.grad is not None, f"input {i} got no gradient"
        torch.testing.assert_close(t.grad, torch.ones_like(t))


def test_frozen_first_input_next_to_trainable_later_one(gc_module):
    """Keying the check off input zero alone made backward bail out early."""
    frozen    = torch.randn(3, 5)
    trainable = torch.randn(3, 5, requires_grad = True)
    out = gc_module.unsloth_offloaded_gradient_checkpoint(
        lambda a, b: a * b, frozen, trainable, use_reentrant = True,
    )
    out.sum().backward()
    torch.testing.assert_close(trainable.grad, frozen)


@pytest.mark.parametrize("preserve", [None, True, False])
def test_matches_pristine_torch_checkpoint(gc_module, preserve):
    kwargs = {} if preserve is None else {"preserve_rng_state" : preserve}

    def run(fn):
        torch.manual_seed(4242)
        h = torch.randn(4, 32, requires_grad = True)
        s = torch.randn(4, 32, requires_grad = True)
        block = lambda a, b: torch.nn.functional.dropout(a + b, p = 0.5, training = True)
        out = fn(block, h, s, use_reentrant = True, **kwargs)
        out.sum().backward()
        return out, h.grad, s.grad, torch.get_rng_state()

    for got, want in zip(run(gc_module.unsloth_offloaded_gradient_checkpoint), run(pristine())):
        torch.testing.assert_close(got, want)


def test_preserve_true_reproduces_the_forward_dropout_mask(gc_module):
    def run(fn):
        torch.manual_seed(11)
        h = torch.randn(4, 32, requires_grad = True)
        block = lambda a: torch.nn.functional.dropout(a * 3.0, p = 0.5, training = True)
        out = block(h) if fn is None else fn(block, h, use_reentrant = True, preserve_rng_state = True)
        out.sum().backward()
        return out, h.grad

    for got, want in zip(run(gc_module.unsloth_offloaded_gradient_checkpoint), run(None)):
        torch.testing.assert_close(got, want)


def test_preserve_false_leaves_rng_advanced(gc_module):
    """Gradients cannot prove the flag arrived - the reference moves with it."""
    def final_state(preserve):
        torch.manual_seed(5)
        h = torch.randn(4, 32, requires_grad = True)
        block = lambda a: torch.nn.functional.dropout(a, p = 0.5, training = True)
        out = gc_module.unsloth_offloaded_gradient_checkpoint(
            block, h, use_reentrant = True, preserve_rng_state = preserve,
        )
        out.sum().backward()
        return torch.get_rng_state()

    assert not torch.equal(final_state(True), final_state(False))


@pytest.mark.parametrize("keyword", ["context_fn", "determinism_check", "debug", "early_stop"])
def test_checkpoint_machinery_keywords_are_dropped_not_bound(gc_module, keyword):
    """Binding one onto the block would TypeError the moment Unsloth patches."""
    def block(x):                      # strict signature: one parameter only
        return x * 2
    value = (lambda: None) if keyword == "context_fn" else "default"
    x = torch.randn(2, 4, requires_grad = True)
    out = gc_module.unsloth_offloaded_gradient_checkpoint(
        block, x, use_reentrant = True, **{keyword : value},
    )
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))


def test_tensor_keyword_requiring_grad_gets_a_gradient(gc_module):
    """Routed positionally so autograd sees them; the flag must not move that tail."""
    def block(hidden, *, side):
        return hidden + side
    hidden = torch.randn(3, 6, requires_grad = True)
    side   = torch.randn(3, 6, requires_grad = True)
    out = gc_module.unsloth_offloaded_gradient_checkpoint(
        block, hidden, side = side, use_reentrant = True, preserve_rng_state = True,
    )
    out.sum().backward()
    torch.testing.assert_close(hidden.grad, torch.ones_like(hidden))
    torch.testing.assert_close(side.grad,   torch.ones_like(side))


def test_non_tensor_keywords_reach_the_block(gc_module):
    seen = {}
    def block(x, *, scale, label):
        seen["scale"], seen["label"] = scale, label
        return x * scale
    x = torch.randn(2, 4, requires_grad = True)
    out = gc_module.unsloth_offloaded_gradient_checkpoint(
        block, x, scale = 3.0, label = "abc", use_reentrant = True,
    )
    out.sum().backward()
    assert seen == {"scale" : 3.0, "label" : "abc"}
    torch.testing.assert_close(x.grad, torch.full_like(x, 3.0))


def test_mixed_tensor_and_constant_keywords(gc_module):
    def block(x, *, weight, scale):
        return x * scale + weight
    x      = torch.randn(3, 6, requires_grad = True)
    weight = torch.randn(3, 6, requires_grad = True)
    out = gc_module.unsloth_offloaded_gradient_checkpoint(
        block, x, weight = weight, scale = 2.0,
        use_reentrant = True, preserve_rng_state = False,
    )
    out.sum().backward()
    torch.testing.assert_close(x.grad,      torch.full_like(x, 2.0))
    torch.testing.assert_close(weight.grad, torch.ones_like(weight))


def test_caller_keyword_dict_is_not_mutated(gc_module):
    """gradient_checkpointing_kwargs is one dict reused across every layer."""
    options = {"preserve_rng_state" : False}
    snapshot = dict(options)
    x = torch.randn(2, 4, requires_grad = True)
    gc_module.unsloth_offloaded_gradient_checkpoint(
        lambda t: t * 2, x, use_reentrant = True, **options,
    )
    assert options == snapshot


def test_functools_partial_bound_flag_still_works(gc_module):
    """The shape gradient_checkpointing_enable actually produces."""
    bound = functools.partial(
        gc_module.unsloth_offloaded_gradient_checkpoint,
        use_reentrant = True, preserve_rng_state = True,
    )
    x = torch.randn(2, 4, requires_grad = True)
    out = bound(lambda t: t * 4, x)
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 4.0))


def test_use_reentrant_false_is_accepted_and_ignored(gc_module):
    """transformers 5.x defaults it False; the shim forces reentrant anyway."""
    x = torch.randn(2, 4, requires_grad = True)
    out = gc_module.unsloth_offloaded_gradient_checkpoint(
        lambda t: t * 5, x, use_reentrant = False,
    )
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 5.0))


@pytest.mark.parametrize("initial", [None, []], ids = ["unpatched-to-None", "import-time-empty-list"])
def test_buffers_are_reinitialised_when_absent(gc_module, monkeypatch, initial):
    """Buffers reinit when absent: None (not []) is the normal starting state after unpatch."""
    monkeypatch.setattr(gc_module, "CPU_BUFFERS", initial, raising = False)
    monkeypatch.setattr(gc_module, "GPU_BUFFERS", None, raising = False)
    called = []
    def fake_init(dtype = None):
        called.append(dtype)
        gc_module.CPU_BUFFERS = [torch.empty(0)]
        gc_module.GPU_BUFFERS = []
    monkeypatch.setattr(gc_module, "initialize_unsloth_gradient_checkpointing", fake_init)

    x = torch.randn(2, 4, requires_grad = True)
    out = gc_module.unsloth_offloaded_gradient_checkpoint(lambda t: t * 2, x, use_reentrant = True)
    out.sum().backward()
    assert called == [x.dtype]


@pytest.mark.parametrize("cpu_buffers", [[torch.empty(0)], []], ids = ["populated", "every-device-keeps"])
def test_existing_buffers_are_not_reinitialised(gc_module, monkeypatch, cpu_buffers):
    """An initialized pool whose CPU_BUFFERS is empty (every device keeps its inputs) is initialized too."""
    monkeypatch.setattr(gc_module, "CPU_BUFFERS", cpu_buffers, raising = False)
    def boom(dtype = None):
        raise AssertionError("must not re-initialise populated buffers")
    monkeypatch.setattr(gc_module, "initialize_unsloth_gradient_checkpointing", boom)
    x = torch.randn(2, 4, requires_grad = True)
    gc_module.unsloth_offloaded_gradient_checkpoint(lambda t: t * 2, x, use_reentrant = True)


def _rng_run(fn):
    torch.manual_seed(808)
    h = torch.randn(4, 16, requires_grad = True)
    block = lambda a: torch.nn.functional.dropout(a * 1.5, p = 0.3, training = True)
    out = fn(block, h, use_reentrant = True, preserve_rng_state = True)
    out.sum().backward()
    return out, h.grad


def test_offloaded_shim_now_agrees_with_unsloth_checkpoint(gc_module):
    reference = _rng_run(pristine())
    for shim in (
        gc_module.unsloth_offloaded_gradient_checkpoint,
        gc_module.unsloth_checkpoint,
    ):
        for got, want in zip(_rng_run(shim), reference):
            torch.testing.assert_close(got, want)


def test_plain_shim_preserves_rng_state_like_torch(gc_module):
    """unsloth_gradient_checkpoint replays the forward's dropout mask, as torch's checkpoint does by default."""
    reference = _rng_run(pristine())
    for got, want in zip(_rng_run(gc_module.unsloth_gradient_checkpoint), reference):
        torch.testing.assert_close(got, want)
    # The surrounding RNG stream continues as if the recompute never drew.
    torch.manual_seed(5)
    h = torch.randn(4, 16, requires_grad = True)
    out = gc_module.unsloth_gradient_checkpoint(
        lambda a: torch.nn.functional.dropout(a, p = 0.3, training = True), h, use_reentrant = True,
    )
    after_forward = torch.get_rng_state()
    out.sum().backward()
    assert torch.equal(torch.get_rng_state(), after_forward)


def test_plain_shim_preserve_rng_state_false_redraws(gc_module):
    """preserve_rng_state=False keeps the old cheaper behaviour: no stash, the recompute redraws."""
    torch.manual_seed(808)
    h = torch.randn(4, 16, requires_grad = True)
    block = lambda a: torch.nn.functional.dropout(a * 1.5, p = 0.3, training = True)
    out = gc_module.unsloth_gradient_checkpoint(block, h, use_reentrant = True, preserve_rng_state = False)
    out.sum().backward()
    assert not torch.equal((out != 0), (h.grad != 0))


def test_tuple_output_with_a_non_tensor_member(gc_module):
    def block(x):
        return (x * 2, None, "meta")
    x = torch.randn(2, 4, requires_grad = True)
    out = gc_module.unsloth_offloaded_gradient_checkpoint(block, x, use_reentrant = True)
    assert out[1] is None and out[2] == "meta"
    out[0].sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))


def test_nested_checkpointing(gc_module):
    inner = lambda t: t * 2
    def outer(t):
        return gc_module.unsloth_offloaded_gradient_checkpoint(inner, t, use_reentrant = True)
    x = torch.randn(2, 4, requires_grad = True)
    out = gc_module.unsloth_offloaded_gradient_checkpoint(outer, x, use_reentrant = True)
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))


def test_all_inputs_frozen_produces_no_graph(gc_module):
    x = torch.randn(2, 4)
    out = gc_module.unsloth_offloaded_gradient_checkpoint(lambda t: t * 2, x, use_reentrant = True)
    assert not out.requires_grad


def test_repeated_calls_are_stable(gc_module):
    """FIRST_PASS / CURRENT_GC_INDEX must not drift over a training loop."""
    for _ in range(5):
        x = torch.randn(2, 4, requires_grad = True)
        out = gc_module.unsloth_offloaded_gradient_checkpoint(
            lambda t: t * 3, x, use_reentrant = True,
        )
        out.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 3.0))


def test_public_signature_is_unchanged(gc_module):
    """An older unsloth calls this newer unsloth_zoo; a signature move breaks it."""
    parameters = inspect.signature(gc_module.unsloth_offloaded_gradient_checkpoint).parameters
    assert list(parameters) == ["function", "args", "use_reentrant", "kwargs"]
    assert parameters["args"].kind  is inspect.Parameter.VAR_POSITIONAL
    assert parameters["kwargs"].kind is inspect.Parameter.VAR_KEYWORD
    assert parameters["use_reentrant"].default is None


@pytest.fixture
def restore_checkpoint_patches(monkeypatch):
    """Restores transformers' checkpoint too; a leftover shim broke test_gemma4_unified_forced_float32."""
    import transformers.modeling_utils

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", torch.utils.checkpoint.checkpoint)
    monkeypatch.setattr(transformers.modeling_utils, "checkpoint", transformers.modeling_utils.checkpoint)
    monkeypatch.delattr(torch.utils.checkpoint, "_old_checkpoint", raising = False)
    monkeypatch.delattr(transformers.modeling_utils, "_unsloth_old_checkpoint", raising = False)
    monkeypatch.delenv("UNSLOTH_PATCHED", raising = False)


@pytest.mark.parametrize(
    "patch_name, unpatch_name",
    [
        ("patch_unsloth_gradient_checkpointing", "unpatch_unsloth_gradient_checkpointing"),
        ("patch_gradient_checkpointing", "unpatch_gradient_checkpointing"),
    ],
)
def test_patch_then_unpatch_restores_torch_exactly(restore_checkpoint_patches, patch_name, unpatch_name):
    """Else every later consumer in the process inherits Unsloth's checkpointing."""
    import transformers.modeling_utils
    from unsloth_zoo import gradient_checkpointing as module

    original = torch.utils.checkpoint.checkpoint
    original_transformers = transformers.modeling_utils.checkpoint
    getattr(module, patch_name)()
    assert torch.utils.checkpoint.checkpoint.__name__ in module._UNSLOTH_CKPT_SHIM_NAMES
    assert transformers.modeling_utils.checkpoint is torch.utils.checkpoint.checkpoint
    getattr(module, unpatch_name)()
    assert torch.utils.checkpoint.checkpoint is original
    # gradient_checkpointing_enable() wraps this one, not torch's.
    assert transformers.modeling_utils.checkpoint is original_transformers


@pytest.mark.parametrize(
    "patch_name, unpatch_name",
    [
        ("patch_unsloth_gradient_checkpointing", "unpatch_unsloth_gradient_checkpointing"),
        ("patch_gradient_checkpointing", "unpatch_gradient_checkpointing"),
    ],
)
def test_unpatch_puts_back_a_wrapper_transformers_already_had(
    restore_checkpoint_patches, monkeypatch, patch_name, unpatch_name
):
    """Not torch's function: the binding transformers held before the patch."""
    import transformers.modeling_utils
    from unsloth_zoo import gradient_checkpointing as module

    def callers_wrapper(function, *args, **kwargs):
        return torch.utils.checkpoint.checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(transformers.modeling_utils, "checkpoint", callers_wrapper)
    getattr(module, patch_name)()
    assert transformers.modeling_utils.checkpoint is not callers_wrapper
    getattr(module, unpatch_name)()
    assert transformers.modeling_utils.checkpoint is callers_wrapper


def test_popping_a_stacked_patch_keeps_torch_and_transformers_in_step(restore_checkpoint_patches):
    """Offloaded then plain: unpatching the plain one restores torch to the offloaded shim via _old_checkpoint, so transformers must match it, not the original."""
    import transformers.modeling_utils
    from unsloth_zoo import gradient_checkpointing as module

    module.patch_unsloth_gradient_checkpointing()
    module.patch_gradient_checkpointing()
    assert transformers.modeling_utils.checkpoint is module.unsloth_gradient_checkpoint
    module.unpatch_gradient_checkpointing()
    assert torch.utils.checkpoint.checkpoint is module.unsloth_offloaded_gradient_checkpoint
    assert transformers.modeling_utils.checkpoint is torch.utils.checkpoint.checkpoint


def test_pristine_checkpoint_is_still_recoverable_after_patching(restore_checkpoint_patches):
    """How the Gemma-4 KV-sharing fix escapes the shim to force use_reentrant=False."""
    from unsloth_zoo import gradient_checkpointing as module

    module.patch_unsloth_gradient_checkpointing()
    recovered = getattr(torch.utils.checkpoint, "_unsloth_pristine_checkpoint", None)
    assert recovered is not None
    assert recovered.__name__ not in module._UNSLOTH_CKPT_SHIM_NAMES
