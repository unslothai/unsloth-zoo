# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

# The one-token decode loop calls kernels that index all E experts: layers split over ranks or with offloaded experts use their own forward.
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("transformers.models.gpt_oss.modeling_gpt_oss")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_LOOP = textwrap.dedent('''
    import json, os, sys
    import torch
    from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
    import transformers.models.gpt_oss.modeling_gpt_oss as M
    import unsloth_zoo.flex_attention as FA
    for name in ("is_flex_attention_decoding", "flex_attention_with_sink_decoding"):
        if not hasattr(FA, name):
            setattr(FA, name, None)
    from unsloth_zoo.temporary_patches import gpt_oss as G
    G.patch_GptOssModel()
    split, calls = sys.argv[1] == "split", {"kernels": 0, "block": 0, "entered": 0}
    def count(name):
        real = getattr(G, name)
        def kernel(mlp, *a, **k):
            calls["kernels"] += 1
            return real(mlp, *a, **k)
        setattr(G, name, kernel)
    for name in ("routed_mlp_forward", "moe_forward_inference", "moe_forward_inference_bf16"):
        count(name)
    torch.manual_seed(0)
    c = GptOssConfig(hidden_size = 64, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
                     num_key_value_heads = 2, head_dim = 16, num_local_experts = 4, num_experts_per_tok = 2,
                     vocab_size = 128, max_position_embeddings = 256, sliding_window = 6,
                     layer_types = ["sliding_attention", "full_attention"])
    c._attn_implementation = "eager"
    model = M.GptOssForCausalLM(c).eval()
    for layer in model.model.layers:
        if split:  # what unsloth sets on a block whose experts it splits
            layer.mlp.__dict__["_unsloth_tp_expert_shard"] = object()
        def block(module, args):
            calls["block"] += args[0].shape[1] == 1
        layer.mlp.register_forward_pre_hook(block)
    if sys.argv[1] == "offload":
        class Swap:   # offloaded layers whose routed experts a hook of the experts module copies in
            _experts = object()
            def enter(self, i, hidden_states = None):
                assert hidden_states is not None, "whole layers were asked for"
                calls["entered"] += 1
            def leave(self, i):
                pass
        model.model.layers._unsloth_block_swap = Swap()
    ids = torch.randint(1, 128, (2, 7), generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        out = model.generate(ids, attention_mask = torch.ones_like(ids), max_new_tokens = 6, do_sample = False,
                             pad_token_id = 0)
    print("RESULT " + json.dumps({"tokens": out.tolist(), "live": M.GptOssModel.forward.__module__, **calls}))
''')


def _run(tmp_path, arg):
    path = tmp_path / "case.py"
    path.write_text(_LOOP)
    env = {k: v for k, v in os.environ.items() if k not in ("UNSLOTH_COMPILE_DISABLE", "UNSLOTH_ENABLE_FLEX_ATTENTION")}
    env.update(UNSLOTH_IS_PRESENT = "1", UNSLOTH_MODEL_NAME = "unsloth/gpt-oss-test", CUDA_VISIBLE_DEVICES = "",
               TORCHDYNAMO_DISABLE = "1", PYTHONPATH = os.pathsep.join(x for x in (_ROOT, env.get("PYTHONPATH")) if x))
    proc = subprocess.run([sys.executable, str(path), arg], capture_output = True, text = True, env = env, timeout = 600)
    line = [x for x in proc.stdout.splitlines() if x.startswith("RESULT ")]
    assert proc.returncode == 0 and line, proc.stdout[-2000:] + proc.stderr[-3000:]
    return json.loads(line[-1][len("RESULT "):])


def test_split_experts_decode_through_the_block(tmp_path):
    whole, split = _run(tmp_path, "whole"), _run(tmp_path, "split")
    assert whole["live"].startswith("unsloth_zoo") and split["live"].startswith("unsloth_zoo")
    # 5 one-token steps over 2 layers
    assert whole["kernels"] >= 10 and whole["block"] == 0, whole
    assert split["kernels"] == 0 and split["block"] == 10, split
    assert whole["tokens"] == split["tokens"]


def test_offloaded_experts_decode_through_the_block(tmp_path):
    whole, offload = _run(tmp_path, "whole"), _run(tmp_path, "offload")
    assert offload["kernels"] == 0 and offload["block"] == 10, offload
    assert offload["entered"] == 10, offload   # the one-token loop ran, not the slower general one
    assert whole["tokens"] == offload["tokens"]
