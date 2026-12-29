# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Runs in a subprocess so torch.compile is identity before unsloth_zoo imports."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

_SUBPROCESS = textwrap.dedent(r"""
import os, sys
os.environ['UNSLOTH_ALLOW_CPU'] = '1'
os.environ['UNSLOTH_MODEL_NAME'] = 'unsloth/gpt-oss-test'
os.environ['UNSLOTH_COMPILE_DISABLE'] = '0'

import torch
def _id_compile(model=None, *a, **k):
    if model is None:
        return lambda fn: fn
    return model
torch.compile = _id_compile

if not torch.cuda.is_available():
    import torch.cuda.memory as _cm
    _cm.mem_get_info = lambda *a, **k: (0, 80 * 1024**3)
    torch.cuda.device_count = lambda: 1
    torch.cuda.get_device_capability = lambda *a, **k: (8, 0)
    class _P:
        major = 8; minor = 0; total_memory = 80 * 1024**3
        multi_processor_count = 108; name = 'stub'
    torch.cuda.get_device_properties = lambda *a, **k: _P()

import unsloth_zoo  # noqa
import unsloth_zoo.temporary_patches.gpt_oss as G
G.patch_GptOssAttention()
import transformers.models.gpt_oss.modeling_gpt_oss as M
from torch.utils._python_dispatch import TorchDispatchMode

assert M.GptOssAttention.forward.__module__ == G.__name__, "attention patch not installed"

class CountSoftmax(TorchDispatchMode):
    def __init__(self):
        super().__init__(); self.n = 0
    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        if func.overloadpacket is torch.ops.aten._softmax:
            self.n += 1
        return func(*args, **(kwargs or {}))

config = M.GptOssConfig(
    hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1,
    num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16,
    num_local_experts = 2, num_experts_per_tok = 1, vocab_size = 100,
    max_position_embeddings = 128, sliding_window = 8, layer_types = ['full_attention'],
)
config._attn_implementation = 'eager'
torch.manual_seed(0)
attn = M.GptOssAttention(config, layer_idx = 0).eval()
with torch.no_grad():
    attn.sinks.normal_()
rope = M.GptOssRotaryEmbedding(config)

B, T = 2, 24
x = torch.randn(B, T, 64)
pos = torch.arange(T).unsqueeze(0).expand(B, -1)
cos_sin = rope(x, pos)
# Causal + left padding (row 1 starts at 5), additive float mask [B, 1, T, T].
keep = torch.ones(B, T, T, dtype = torch.bool).tril()
keep[1, :, :5] = False
keep[1, :5, :] = torch.eye(T, dtype = torch.bool)[:5]
mask = torch.zeros(B, 1, T, T).masked_fill(~keep.unsqueeze(1), torch.finfo(torch.float32).min)

def run():
    with torch.no_grad(), CountSoftmax() as c:
        out = attn(x.clone(), position_embeddings = cos_sin, attention_mask = mask)[0]
    return out, c.n

full, n_full = run()
G._EAGER_ATTENTION_CHUNK_BYTES = 1  # one query row per chunk
chunked, n_chunked = run()
assert n_full == 1, n_full
assert n_chunked == T, n_chunked
diff = (full - chunked).abs().max().item()
assert torch.allclose(full, chunked, rtol = 1e-5, atol = 1e-6), diff

# A broadcast [B, 1, 1, T] mask keeps its single query row in every chunk.
mask1 = mask[:, :, -1:, :].clone()
with torch.no_grad():
    G._EAGER_ATTENTION_CHUNK_BYTES = 1 << 40
    a = attn(x.clone(), position_embeddings = cos_sin, attention_mask = mask1)[0]
    G._EAGER_ATTENTION_CHUNK_BYTES = 1
    b = attn(x.clone(), position_embeddings = cos_sin, attention_mask = mask1)[0]
assert torch.allclose(a, b, rtol = 1e-5, atol = 1e-6)

# The plan counts what one row really holds: its scores, a float32 copy of them and the float32 result.
class PeakScores(TorchDispatchMode):
    held = 0
    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        out = func(*args, **(kwargs or {}))
        if func.overloadpacket is torch.ops.aten._softmax:
            copy = 0 if x.dtype == torch.float32 else args[0].nbytes
            PeakScores.held = x.element_size() * out.numel() + copy + out.nbytes
        return out

for dtype in (torch.float32, torch.bfloat16):
    attn, x, mask = attn.to(dtype), x.to(dtype), mask.to(dtype)
    cos_sin = tuple(t.to(dtype) for t in cos_sin)
    G._EAGER_ATTENTION_CHUNK_BYTES = 1 << 40
    with torch.no_grad(), PeakScores():
        attn(x.clone(), position_embeddings = cos_sin, attention_mask = mask)
    G._EAGER_ATTENTION_CHUNK_BYTES = PeakScores.held
    assert run()[1] == 1, dtype
    G._EAGER_ATTENTION_CHUNK_BYTES = PeakScores.held - 1
    assert run()[1] == 2, dtype
attn, x, mask, cos_sin = attn.float(), x.float(), mask.float(), rope(x.float(), pos)

if torch.cuda.is_available():
    # By default the budget is half the free CUDA memory: single shot while it fits, chunks once it does not.
    G._EAGER_ATTENTION_CHUNK_BYTES = None
    G._EAGER_ATTENTION_CHECK_BYTES = 0
    attn, x, mask = attn.cuda(), x.cuda(), mask.cuda()
    cos_sin = tuple(t.cuda() for t in cos_sin)
    roomy, n_roomy = run()
    torch.cuda.mem_get_info = lambda *a, **k: (0, 0)
    torch.cuda.memory_reserved = torch.cuda.memory_allocated
    tight, n_tight = run()
    assert (n_roomy, n_tight) == (1, T), (n_roomy, n_tight)
    assert torch.allclose(roomy, tight, rtol = 1e-4, atol = 1e-5)
print('CHUNK_OK', n_full, n_chunked, diff)
""")


_STOCK = textwrap.dedent(r"""
import os
os.environ['UNSLOTH_ALLOW_CPU'] = '1'
os.environ['UNSLOTH_MODEL_NAME'] = 'unsloth/gpt-oss-test'
import torch, unsloth_zoo
import unsloth_zoo.temporary_patches.gpt_oss as G
import transformers.models.gpt_oss.modeling_gpt_oss as M
import transformers.models.llama.modeling_llama as other
others = other.eager_attention_forward
G.patch_GptOssAttention(); once = M.eager_attention_forward
G.patch_GptOssAttention()
assert M.eager_attention_forward is once and not hasattr(once.__wrapped__, '__wrapped__'), "patched once"
assert other.eager_attention_forward is others, "other models keep theirs"
if os.environ['REWRITE'] == '1':
    from unsloth_zoo.compiler import unsloth_compile_transformers
    unsloth_compile_transformers('gpt_oss')
    assert 'unsloth_compiled' in M.GptOssAttention.forward.__module__
    G.patch_GptOssAttention()
assert M.GptOssAttention.forward.__module__ != G.__name__, "this is the attention of Transformers"
config = M.GptOssConfig(
    hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, head_dim = 16, num_local_experts = 2, num_experts_per_tok = 1, vocab_size = 100,
    max_position_embeddings = 128, sliding_window = 8, layer_types = ['full_attention', 'sliding_attention'],
)
config._attn_implementation = 'eager'
torch.manual_seed(0)
model = M.GptOssForCausalLM(config).eval()
torch.nn.init.normal_(model.model.layers[0].self_attn.sinks)
ids = torch.randint(3, 100, (2, 24)); mask = torch.ones_like(ids); mask[1, :5] = 0
rows = []
matmul = torch.matmul
def counted(a, b, **k):
    rows.append(a.shape[-2]); return matmul(a, b, **k)
torch.matmul = counted
def run(grad = False, **k):
    rows.clear()
    with torch.set_grad_enabled(grad):
        out = model(input_ids = ids, attention_mask = mask, **k)
    return out.logits, max(rows)
G._EAGER_ATTENTION_CHUNK_BYTES = 1 << 40
full, one = run()
G._EAGER_ATTENTION_CHUNK_BYTES = 7 * 2 * 4 * 25 * 16
split, few = run()
assert (one, few) == (24, 7), (one, few)
assert torch.allclose(full, split, rtol = 1e-5, atol = 1e-5), (full - split).abs().max()
with torch.no_grad():
    out = model(input_ids = ids, attention_mask = mask, output_attentions = True)
assert [a.shape[-2] for a in out.attentions] == [24, 24], "asking for the weights returns them"
model.config.output_attentions = True
assert run()[1] == 24
model.config.output_attentions = False

model.requires_grad_(False)
assert run(grad = True)[1] == 7, "a frozen model has no gradients"
for name in ('q_proj', 'k_proj', 'v_proj'):
    weight = getattr(model.model.layers[-1].self_attn, name).weight.requires_grad_(True)
    assert run(grad = True)[1] == 24, name
    weight.requires_grad_(False)

attn = model.model.layers[0].self_attn
x = torch.randn(2, 24, 64); rope = model.model.rotary_emb(x, torch.arange(24)[None])
causal = torch.zeros(2, 1, 24, 24).masked_fill(~torch.ones(24, 24, dtype = torch.bool).tril(), torch.finfo(torch.float32).min)
def attend(mask, budget):
    G._EAGER_ATTENTION_CHUNK_BYTES = budget
    rows.clear()
    with torch.no_grad():
        return attn(x, position_embeddings = rope, attention_mask = mask)[0], max(rows)
masks = [causal, causal[:, :, -1:], None]
if hasattr(attn, 'layer_type'):
    masks.append({'full_attention': causal, 'sliding_attention': None})
for m in masks:
    whole = attend(causal if isinstance(m, dict) else m, 1 << 40)[0]
    parts, most = attend(m, 7 * 2 * 4 * 25 * 16)
    assert most == 7 and torch.allclose(whole, parts, rtol = 1e-5, atol = 1e-5), type(m)
if not hasattr(attn, 'layer_type'):
    try:
        attend({'full_attention': causal}, 1)
    except (KeyError, TypeError):
        pass
    else:
        raise AssertionError('a mask that cannot be chosen must not be dropped')

G._EAGER_ATTENTION_CHUNK_BYTES = 7 * 2 * 4 * 25 * 16
model.requires_grad_(True).train()
assert run(grad = True)[1] == 24, "training is never split"
print('STOCK_OK')
""")


@pytest.mark.parametrize("rewrite", ["0", "1"], ids = ["transformers", "rewritten"])
@pytest.mark.parametrize("off", [{"UNSLOTH_COMPILE_DISABLE": "1"}, {"UNSLOTH_ENABLE_FLEX_ATTENTION": "0"}], ids = ["compile", "flex"])
def test_the_attention_of_transformers_splits_too(off, rewrite, tmp_path):
    if rewrite == "1" and "UNSLOTH_COMPILE_DISABLE" not in off:
        off = {**off, "TORCH_COMPILE_DISABLE": "1"}
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_NVML_BASED_CUDA_CHECK"}
    env.update(UNSLOTH_COMPILE_DISABLE = "0", CUDA_VISIBLE_DEVICES = "", REWRITE = rewrite, UNSLOTH_COMPILE_LOCATION = str(tmp_path))
    r = subprocess.run([sys.executable, "-c", _STOCK], capture_output = True, text = True, timeout = 600, env = {**env, **off})
    assert r.returncode == 0 and "STOCK_OK" in r.stdout, (r.stdout[-3000:], r.stderr[-3000:])


def test_eval_attention_chunks_match_single_shot():
    # An NVML-based check reports CUDA on a GPU host whose devices are hidden, then CUDA init fails.
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_NVML_BASED_CUDA_CHECK"}
    r = subprocess.run([sys.executable, "-c", _SUBPROCESS], capture_output = True, text = True, timeout = 600, env = env)
    assert r.returncode == 0 and "CHUNK_OK" in r.stdout, (r.stdout[-3000:], r.stderr[-3000:])
