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

"""Regression tests for guarded GRPO device_synchronize with live per-step offload/dispatch detection."""

import ast
import inspect
import types

import torch
import torch.nn as nn

import unsloth_zoo.rl_replacements as rl


def _extract_sync_helper():
    src = inspect.getsource(rl.grpo_accumulated_loss)
    tree = ast.parse(src)
    return src, tree


def test_grpo_accumulated_loss_has_no_unconditional_device_synchronize():
    _, tree = _extract_sync_helper()
    bare_sync_lines = []
    parent_map = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "device_synchronize":
            stmt = parent_map.get(node)
            enclosing = parent_map.get(stmt)
            if not (isinstance(enclosing, ast.If) and "_grpo_needs_offload_sync" in ast.unparse(enclosing.test)):
                in_verify = False
                cur = enclosing
                while cur is not None:
                    if isinstance(cur, ast.If) and "_pack_verify" in ast.unparse(cur.test):
                        in_verify = True
                        break
                    cur = parent_map.get(cur)
                if not in_verify:
                    bare_sync_lines.append(getattr(node, "lineno", -1))

    assert bare_sync_lines == [], f"Found unconditional device_synchronize() calls at relative lines {bare_sync_lines}"


def test_grpo_offload_sync_detection_tracks_all_dynamic_mutations(monkeypatch):
    """Live per-step detection must track accelerate _hf_hook, nested SequentialHook, submodule/wrapper
    block-swap, callable & function offload/dispatch pre-hooks, CPU/meta parameter moves, multi-device
    dispatch, and OffloadedEmbedding without stale caching, while benign hooks do not trigger false syncs."""
    fn = rl._grpo_model_needs_offload_sync

    class _DummyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 16)
            self.layers = nn.ModuleList([nn.Linear(16, 16), nn.Linear(16, 16)])
            self.lm_head = nn.Linear(16, 32)

        def get_input_embeddings(self):
            return self.embed

    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = _DummyLM().to(device)
    if device != "cuda":
        assert fn(m, m.lm_head.weight) is True
        return

    # 1. Pure single-GPU model -> NO sync needed.
    assert fn(m, m.lm_head.weight) is False

    # 2. Benign PyTorch forward pre-hook (e.g. LoRA / telemetry) -> NO false positive.
    handle = m.layers[0].register_forward_pre_hook(lambda mod, inp: None)
    assert fn(m, m.lm_head.weight) is False
    handle.remove()

    # 3. Accelerate _hf_hook + nested SequentialHook -> sync True & io_same_decice cleared recursively.
    child_hook = types.SimpleNamespace(io_same_decice = True)
    seq_hook = types.SimpleNamespace(io_same_decice = True, hooks = [child_hook])
    m.layers[0]._hf_hook = seq_hook
    assert fn(m, m.lm_head.weight) is True
    assert seq_hook.io_same_decice is False
    assert child_hook.io_same_decice is False
    del m.layers[0]._hf_hook
    assert fn(m, m.lm_head.weight) is False

    # 4. Submodule _unsloth_block_swap (gpt_oss pattern) & wrapped forward._unsloth_block_swap (block_swap.py).
    m.layers._unsloth_block_swap = object()
    assert fn(m, m.lm_head.weight) is True
    del m.layers._unsloth_block_swap
    assert fn(m, m.lm_head.weight) is False

    orig_fwd = m.layers[1].forward
    def _wrapped_fwd(*a, **kw):
        return orig_fwd(*a, **kw)
    _wrapped_fwd._unsloth_block_swap = object()
    m.layers[1].forward = _wrapped_fwd
    assert fn(m, m.lm_head.weight) is True
    del m.layers[1].forward
    assert fn(m, m.lm_head.weight) is False

    # 5a. Custom offload/dispatch forward_pre_hook callable class -> sync True.
    class _CustomOffloadPreHook:
        def __call__(self, mod, inp):
            return None
    h2 = m.layers[1].register_forward_pre_hook(_CustomOffloadPreHook())
    assert fn(m, m.lm_head.weight) is True
    h2.remove()
    assert fn(m, m.lm_head.weight) is False

    # 5b. Plain function offload/dispatch pre-hook -> sync True.
    def custom_offload_pre_hook(mod, inp):
        return None
    h3 = m.layers[1].register_forward_pre_hook(custom_offload_pre_hook)
    assert fn(m, m.lm_head.weight) is True
    h3.remove()
    assert fn(m, m.lm_head.weight) is False

    # 6. Dynamic placement mutation: move a middle layer to CPU without hf_device_map or hooks -> sync True.
    m.layers[1].to("cpu")
    assert fn(m, m.lm_head.weight) is True
    m.layers[1].to(device)
    assert fn(m, m.lm_head.weight) is False

    # 7. Dynamic placement mutation: move input embedding to CPU -> sync True.
    m.embed.to("cpu")
    assert fn(m, m.lm_head.weight) is True
    m.embed.to(device)
    assert fn(m, m.lm_head.weight) is False

    # 8. Multi-device or CPU/disk hf_device_map -> sync True; single GPU map -> False.
    m.hf_device_map = {"embed": 0, "layers": "cpu"}
    assert fn(m, m.lm_head.weight) is True
    m.hf_device_map = {"embed": 0, "layers": 1}
    assert fn(m, m.lm_head.weight) is True
    m.hf_device_map = {"": 0}
    assert fn(m, m.lm_head.weight) is False

    # 9. OffloadedEmbedding anywhere in tree -> sync True.
    OffloadedEmbedding = type("OffloadedEmbedding", (nn.Module,), {})
    orig_embed = m.embed
    m.embed = OffloadedEmbedding()
    assert fn(m, m.lm_head.weight) is True
    m.embed = orig_embed
    assert fn(m, m.lm_head.weight) is False

    # 10. Kill-switch UNSLOTH_GRPO_FORCE_SYNC=1 always forces sync True and still clears io_same_decice.
    monkeypatch.setenv("UNSLOTH_GRPO_FORCE_SYNC", "1")
    h_flag = types.SimpleNamespace(io_same_decice = True)
    m.layers[0]._hf_hook = h_flag
    assert fn(m, m.lm_head.weight) is True
    assert h_flag.io_same_decice is False
    del m.layers[0]._hf_hook
