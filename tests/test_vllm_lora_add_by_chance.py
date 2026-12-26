# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""vLLM's own LoRA: an update under half a step of a layer's output still reaches it on average."""

import importlib
import importlib.util
import inspect
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
BF16 = torch.bfloat16
OLD_ADD = "        tiled_out = tl.load(c_ptr, mask=c_mask)\n        tiled_c += tiled_out\n"
KERNELS = """
import fake_triton_jit as triton
tl = None

@triton.jit
def do_expand_kernel(c_ptr, c_mask, ADD_INPUTS):
    if ADD_INPUTS:
{add}
    tl.store(c_ptr, tiled_c, mask=c_mask)

@triton.jit
def _lora_expand_kernel(*args):
    do_expand_kernel(*args)

def _lora_expand(*args):
    return _lora_expand_kernel["grid"](*args)
"""


@pytest.fixture
def add(monkeypatch):
    """The module, as vLLM's worker processes load it, with nothing installed."""
    path = ROOT / "unsloth_zoo_downloads" / "vllm_lora_add.py"
    spec = importlib.util.spec_from_file_location("_vllm_lora_add_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising = False)
    monkeypatch.delenv(module._INHERITED, raising = False)
    return module


@pytest.fixture
def op(tmp_path, monkeypatch, add):
    """A module with vLLM's structure, kernels that only say who ran, and the text `with_text` for the addition."""
    calls = []

    class Jit:
        def __init__(self, fn):
            self.fn, self.source, self.fails = fn, inspect.getsource(fn), False

        def __getitem__(self, grid):
            def launch(*args):
                if self.fails:
                    raise RuntimeError("no kernel for this card")
                inner = self.fn.__globals__["do_expand_kernel"].source
                calls.append("by chance" if "0xFFFF0000" in inner else "vLLM")
            return launch

    monkeypatch.setitem(sys.modules, "fake_triton_jit", types.SimpleNamespace(jit = Jit))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(add, "_CHANGES", {"fake_vllm_kernels": add._install})

    def with_text(text = OLD_ADD):
        (tmp_path / "fake_vllm_kernels.py").write_text(KERNELS.format(add = text), encoding = "utf-8")
        sys.modules.pop("fake_vllm_kernels", None)
        importlib.invalidate_caches()
        return calls

    yield with_text
    sys.modules.pop("fake_vllm_kernels", None)
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "_AfterImport"]


def test_the_kernel_replaces_vllms_and_the_switch_gives_it_back(add, op, monkeypatch, capsys):
    calls = op()
    assert add.install() and add.installed() and add.install()
    module = sys.modules["fake_vllm_kernels"]
    module._lora_expand()
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    module._lora_expand()
    assert calls == ["by chance", "vLLM"]
    add.say_not_installed()
    assert capsys.readouterr().out == ""


def test_an_unknown_vllm_runs_as_before_and_says_so_once(add, op, capsys):
    calls = op("        tiled_c = tiled_c + tl.load(c_ptr, mask=c_mask)")
    assert not add.install() and not add.installed()
    sys.modules["fake_vllm_kernels"]._lora_expand()
    assert calls == ["vLLM"]
    for _ in range(3): add.say_not_installed()
    assert capsys.readouterr().out.count("Unsloth: vLLM adds the LoRA in 16 bit") == 1


def test_a_failed_launch_goes_to_vllms_kernel(add, op, capsys):
    calls = op()
    add.install()
    module = sys.modules["fake_vllm_kernels"]
    module._lora_expand_kernel.by_chance.fails = True
    module._lora_expand()
    module._lora_expand()
    assert calls == ["vLLM"] * 2 and not add.installed()
    assert capsys.readouterr().out.count("no kernel for this card") == 1


@pytest.mark.parametrize("rows, slices, rank, tile", [
    (1, 1, 16, (16, 16, 4)), (64, 1, 8, (16, 16, 4)), (65, 1, 16, (32, 16, 4)), (16, 3, 16, (16, 16, 4)),
    (32, 2, 32, (32, 16, 4)), (64, 2, 16, (64, 16, 2)), (4096, 3, 32, (64, 16, 2)),
    (1, 1, 64, (16, 32, 4)), (2048, 1, 64, (32, 32, 4)), (1, 2, 64, (16, 32, 4)), (256, 2, 64, (64, 16, 2)),
    (64, 3, 32, None), (32, 3, 64, None),  # vLLM's is as fast
])
def test_the_tile_fits_the_rows(add, monkeypatch, rows, slices, rank, tile):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation = True: True)
    monkeypatch.setattr(torch.version, "hip", None)
    asked = []

    def configs(op_type, max_loras, batch, hidden_size, rank, num_slices, add_inputs = None):
        asked.append(op_type)
        warps = 8 if max_loras == 9 else 4  # a tile that somebody tuned
        return dict(block_m = 64, block_n = 64, block_k = 32, num_warps = warps, num_ctas = 1, num_stages = 2)

    def ask(op_type = "expand", max_loras = 2):
        return get(op_type = op_type, max_loras = max_loras, batch = rows, hidden_size = 3000, rank = rank, num_slices = slices, add_inputs = True)

    get, plain = add._fitting(configs), dict(block_m = 64, block_n = 64, block_k = 32, num_warps = 4, num_ctas = 1, num_stages = 2)
    want = plain if tile is None else dict(plain, block_m = tile[0], block_k = tile[1], num_warps = tile[2])
    assert ask() == want and ask() is ask() and asked == ["expand"]
    assert ask("shrink") == plain and ask(max_loras = 9) == dict(plain, num_warps = 8)
    get.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation = True: False)
    assert ask() == plain


@pytest.mark.parametrize("value, installs", [(None, False), ("0", False), ("1", True)])
@pytest.mark.parametrize("imported", [False, True])
def test_a_process_that_vllm_starts(add, op, monkeypatch, value, installs, imported):
    calls = op()
    if value is not None: monkeypatch.setenv(add._INHERITED, value)
    if imported: importlib.import_module("fake_vllm_kernels")
    add.register()
    importlib.import_module("fake_vllm_kernels")._lora_expand()
    assert calls == ["by chance" if installs else "vLLM"]


def test_vllm_finds_the_plugin_and_children_inherit_it(add, op, monkeypatch):
    text = (ROOT / "pyproject.toml").read_text(encoding = "utf-8")
    group = text.partition('[project.entry-points."vllm.general_plugins"]')[2].partition("\n[")[0]
    assert '"unsloth_zoo_downloads.vllm_lora_add:register"' in group
    op()
    monkeypatch.setenv(add._INHERITED, "0")
    add.install()
    assert os.environ[add._INHERITED] == "0"  # a user's choice stays
    monkeypatch.delenv(add._INHERITED)
    add.install()
    assert os.environ[add._INHERITED] == "1"


@pytest.mark.parametrize("mode", [None, "auto", "Nearest", "stochastic", "sr", "rtn", "round_to_nearest", "", "what"])
def test_the_switch_is_the_one_of_the_merges(add, monkeypatch, mode):
    SU = pytest.importorskip("unsloth_zoo.saving_utils")
    if mode is not None: monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert add.wanted() is (SU._merge_rounding_mode() != "nearest")


@pytest.mark.parametrize("dtype, experts, fused, dual, dense, installed, keeps", [
    (BF16, False, True, False, None, True, True),
    (BF16, True, True, False, None, True, False),   # fused experts have a LoRA kernel of their own
    (BF16, True, False, False, None, True, True),
    (torch.float16, False, False, False, None, True, False),
    (BF16, False, False, True, None, True, False),  # two streams: vLLM adds the finished term itself
    (BF16, False, False, False, "1", True, False),  # torch's matmul in place of the kernel
    (BF16, False, False, False, None, False, False),
])
def test_when_the_trainer_may_keep_the_whole_lora(monkeypatch, dtype, experts, fused, dual, dense, installed, keeps):
    VU = pytest.importorskip("unsloth_zoo.vllm_utils")
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising = False)
    monkeypatch.delenv("UNSLOTH_VLLM_DENSE_LORA", raising = False)
    if dense: monkeypatch.setenv("UNSLOTH_VLLM_DENSE_LORA", dense)
    monkeypatch.setattr(VU.vllm_lora_add, "installed", lambda: installed)
    layer = type("FusedMoEWithLoRA" if fused else "RowParallelLinearWithLoRA", (), {"_enable_aux_cuda_stream": dual})()
    monkeypatch.setattr(VU, "_get_vllm_lora_manager", lambda model: types.SimpleNamespace(modules = {"a": layer}))
    runner = types.SimpleNamespace(model_config = types.SimpleNamespace(dtype = dtype))
    monkeypatch.setattr(VU, "_get_vllm_model_runner", lambda model: runner)
    lora = types.SimpleNamespace(lora_A = 1)
    name = "layers.0.mlp.experts.0.up_proj" if experts else "layers.0.self_attn.q_proj"
    model = types.SimpleNamespace(named_modules = lambda: [(name, lora)])
    assert VU._vllm_lora_keeps_updates(model) is keeps


def test_the_installed_vllm_has_the_text_that_is_replaced(add):
    pytest.importorskip("vllm.lora.ops.triton_ops.lora_expand_op")
    layer = importlib.import_module(add._LAYER).BaseLinearLayerWithLoRA
    assert add.install(), add._state["problem"]
    done = "_unsloth_add_streams" in getattr(layer.__dict__.get("_apply_async_impl"), "__code__", add.wanted.__code__).co_names
    assert done == ("_apply_async_impl" in layer.__dict__)


def _reference(out, term):
    """The kernel's addition in torch."""
    word = 0xFFFFFFFF
    bits = lambda t: t.float().view(torch.int32).to(torch.int64) & word
    columns = torch.arange(1, out.shape[1] + 1, device = out.device)[None]
    x = (((bits(out) | (bits(term) >> 16)) * 2246822519 + columns * 2654435769) & word) >> 16
    total = (bits(out.float() + term.float()) + x) & word & 0xFFFF0000
    total = torch.where(total >= 1 << 31, total - (1 << 32), total)
    return total.to(torch.int32).view(torch.float32).to(out.dtype)


@pytest.mark.parametrize("size", [1e-4, 2e-3, 3e-1])
def test_a_small_update_arrives_on_average(size):
    g = torch.Generator().manual_seed(0)
    out = torch.randn(512, 384, generator = g).to(BF16)
    term = (torch.randn(512, 384, generator = g) * size).to(BF16)
    new = _reference(out, term)
    moved, want = (new.float() - out.float()).double(), term.double()
    # The noise of one rounding step per value, averaged over all of them.
    noise = ((new.float() - out.float() - term.float()).double() * want).square().sum().sqrt()
    assert ((moved * want).sum() - want.square().sum()).abs() < 5 * noise
    exact = out.float() + term.float()
    assert ((new.float() - exact).abs() <= torch.maximum(out.float().abs(), exact.abs()) * 2.0 ** -7).all()
    if size == 1e-4:  # vLLM's own order
        assert (((out + term).float() - out.float()).double() * want).sum() < 0.1 * want.square().sum()


LAYER = """
class BaseLinearLayerWithLoRA:
    def _apply_async_impl(self, output, lora_result):
        # output.add_(lora_result) below needs zeros
{add}
        return output
"""


@pytest.mark.parametrize("text, taken", [("        output.add_(lora_result)", True), ("        output = output + lora_result", False)])
def test_the_addition_of_the_two_streams(add, op, tmp_path, monkeypatch, text, taken):
    op()
    (tmp_path / "fake_vllm_layer.py").write_text(LAYER.format(add = text), encoding = "utf-8")
    monkeypatch.setitem(add._CHANGES, "fake_vllm_layer", add._install_streams)
    seen = []
    monkeypatch.setattr(add, "add_streams", lambda out, term: seen.append(1) or out.add_(term))
    add.install()
    layer = importlib.import_module("fake_vllm_layer").BaseLinearLayerWithLoRA()
    assert layer._apply_async_impl(torch.ones(2, 3), torch.ones(2, 3)).tolist() == [[2.0] * 3] * 2
    assert add.adds_on_two_streams() is taken and len(seen) == taken


@pytest.mark.parametrize("imported", [False, True])
def test_a_worker_of_an_unknown_vllm_still_starts(add, op, tmp_path, monkeypatch, imported):
    calls = op()
    (tmp_path / "fake_vllm_layer.py").write_text("class Renamed: pass\n", encoding = "utf-8")
    monkeypatch.setattr(add, "_CHANGES", {"fake_vllm_layer": add._install_streams, "fake_vllm_kernels": add._install})
    monkeypatch.delitem(sys.modules, "fake_vllm_layer", raising = False)
    monkeypatch.setenv(add._INHERITED, "1")
    if imported: importlib.import_module("fake_vllm_layer")
    add.register()
    assert importlib.import_module("fake_vllm_layer").Renamed
    importlib.import_module("fake_vllm_kernels")._lora_expand()
    assert calls == ["by chance"] and add.installed() and not add.adds_on_two_streams()


def test_the_two_streams_without_a_card_add_as_vllm_does(add):
    add._state["streams"] = True
    out, term = torch.randn(3, 5).to(BF16), torch.randn(3, 5).to(BF16)
    want = out + term
    add.add_streams(out, term)
    assert torch.equal(out, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")
@pytest.mark.parametrize("rows, cols, wider", [(1, 1024, 0), (7, 3000, 0), (128, 9216, 0), (5, 1500, 40)])
def test_the_two_streams_on_a_card(add, monkeypatch, rows, cols, wider):
    pytest.importorskip("triton")
    add._state["streams"] = True
    g = torch.Generator("cuda").manual_seed(rows)
    whole = torch.randn(rows, cols + wider, device = "cuda", generator = g).to(BF16)
    term = (torch.randn(rows, cols, device = "cuda", generator = g) * 1e-3).to(BF16)
    term[::3] = 0
    before = whole.clone()
    add.add_streams(whole[:, :cols], term)
    assert add.adds_on_two_streams(), add._state["problem"]
    assert torch.equal(whole[:, :cols], _reference(before[:, :cols], term))
    assert torch.equal(whole[:, cols:], before[:, cols:])
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    out = before.clone()
    add.add_streams(out[:, :cols], term)
    assert torch.equal(out[:, :cols], before[:, :cols] + term)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")
@pytest.mark.parametrize("widths", [[2560], [1024, 256, 256], [1000, 1000, 1000]])
@pytest.mark.parametrize("rows", [1, 5, 64, 700, 4096])
@pytest.mark.parametrize("adapters, rank", [(1, 16), (3, 16), (1, 64)])
def test_vllms_kernel_with_several_loras(add, monkeypatch, widths, rows, adapters, rank):
    op = pytest.importorskip("vllm.lora.ops.triton_ops.lora_expand_op")
    original = op._lora_expand_kernel
    monkeypatch.setattr(op, "_lora_expand_kernel", getattr(original, "original", original))
    monkeypatch.setattr(op, "get_lora_op_configs", getattr(op, "get_lora_op_configs", None))
    assert add.install(), add._state["problem"]
    g = torch.Generator("cuda").manual_seed(rows)
    rand = lambda *shape: torch.randn(*shape, device = "cuda", generator = g)
    slots, total = 4, sum(widths)
    B = [(rand(slots, n, rank) * 1e-3).to(BF16) for n in widths]
    x = rand(len(widths), rows, rank) * 0.1
    # One row in seven has no LoRA; the others are dealt to the adapters.
    mapping = torch.arange(rows, device = "cuda") % adapters
    mapping[3::7] = -1
    ids = torch.unique(mapping)
    pad = lambda t, fill: torch.cat([t, t.new_full((slots + 1 - len(t),), fill)])
    counts = torch.stack([(mapping == i).sum() for i in ids])
    meta = dict(
        token_lora_mapping = mapping,
        token_indices_sorted_by_lora_ids = torch.sort(mapping, stable = True).indices,
        num_tokens_per_lora = pad(counts, 0),
        lora_token_start_loc = torch.cat([counts.new_zeros(1), torch.cumsum(pad(counts, 0), 0)]),
        lora_ids = pad(ids, -1),
        no_lora_flag_cpu = torch.tensor([False]),
    )
    parameter = inspect.signature(op._lora_expand).parameters.get("num_active_loras")
    if parameter is not None:
        meta["num_active_loras"] = slots + 1 if parameter.annotation is int else torch.tensor([len(ids)])
    out = rand(rows, total + 24).to(BF16)

    def run(target, mode, add_inputs = True):
        monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
        op._lora_expand(x, B, target, offset_start = 8, add_inputs = add_inputs, **meta)
        return target

    term = run(torch.zeros_like(out), "nearest", add_inputs = False)
    got, plain, want = run(out.clone(), "auto"), run(out.clone(), "nearest"), out.clone()
    assert add._state["launches"] == 1 and add.installed()
    served, start = mapping >= 0, 8
    for n in widths:
        part = slice(start, start + n)
        want[:, part] = torch.where(served[:, None], _reference(out[:, part], term[:, part]), out[:, part])
        start += n
    assert torch.equal(got, want)
    plain_want = out.clone()
    plain_want[served] += term[served]
    assert torch.equal(plain, plain_want)
