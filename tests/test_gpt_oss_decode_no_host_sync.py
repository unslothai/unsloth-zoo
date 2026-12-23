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

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_STEP = textwrap.dedent('''
    import json, os
    os.environ.setdefault("UNSLOTH_MODEL_NAME", "unsloth/gpt-oss-test")
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers.cache_utils import StaticCache
    from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
    import transformers.models.gpt_oss.modeling_gpt_oss as M
    from unsloth_zoo.temporary_patches import gpt_oss as G
    import unsloth_zoo.flex_attention as FA
    # Without a GPU these are missing and the attention patch would not install; CPU eval never calls them.
    def _unused(*a, **k):
        raise AssertionError("flex attention is not used by CPU eval")
    for name in ("flex_attention_with_sink", "flex_attention_with_sink_inference", "flex_attention_add_sinks"):
        if getattr(FA, name, None) is None:
            setattr(FA, name, _unused)
    for name in ("is_flex_attention_decoding", "flex_attention_with_sink_decoding"):
        if not hasattr(FA, name):
            setattr(FA, name, None)
    G.patch_GptOssAttention(); G.patch_GptOssModel()
    for cls in (M.GptOssAttention, M.GptOssModel):
        assert cls.forward.__module__ == G.__name__, f"{cls.__name__} is not patched"
    c = GptOssConfig(hidden_size = 64, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
                     num_key_value_heads = 2, head_dim = 16, num_local_experts = 4, num_experts_per_tok = 2,
                     vocab_size = 256, max_position_embeddings = 512, sliding_window = 6,
                     layer_types = ["sliding_attention", "full_attention"])
    c._attn_implementation = "eager"
    torch.manual_seed(0)
    model = M.GptOssForCausalLM(c).eval()

    class Reads(TorchDispatchMode):
        count = 0
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            if "_local_scalar_dense" in str(func):
                Reads.count += 1
            return func(*args, **(kwargs or {}))

    ids = torch.randint(1, 256, (2, 14), generator = torch.Generator().manual_seed(1))
    reads, diffs = [], []
    try:
        cache = StaticCache(config = c, max_cache_len = 32)
    except TypeError:
        cache = StaticCache(c, 32)
    with torch.no_grad():
        full = model(input_ids = ids, attention_mask = torch.ones_like(ids), use_cache = False).logits
        model(input_ids = ids[:, :4], attention_mask = torch.ones(2, 4, dtype = torch.long), past_key_values = cache, use_cache = True)
        for i in range(4, 14):  # fills the 6-slot window, then wraps it
            Reads.count = 0
            with Reads():
                out = model(input_ids = ids[:, i : i + 1], attention_mask = torch.ones(2, i + 1, dtype = torch.long),
                            past_key_values = cache, use_cache = True).logits
            reads.append(Reads.count)
            diffs.append(float((out[:, 0] - full[:, i]).abs().max() / full.abs().max()))
    print("RESULT " + json.dumps([reads, diffs]))
''')


def test_static_cache_step_reads_nothing_on_the_host_and_matches_the_full_forward(tmp_path):
    script = tmp_path / "step.py"
    script.write_text(_STEP)
    env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", CUDA_VISIBLE_DEVICES = "",
               PYTHONPATH = _ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    # Either can turn the patches off, and CI sets the first.
    for name in ("UNSLOTH_COMPILE_DISABLE", "UNSLOTH_ENABLE_FLEX_ATTENTION"):
        env.pop(name, None)
    proc = subprocess.run([sys.executable, str(script)], capture_output = True, text = True, env = env, timeout = 600)
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert lines, proc.stdout[-3000:] + proc.stderr[-6000:]
    reads, diffs = json.loads(lines[-1][len("RESULT "):])
    assert reads == [0] * len(reads), reads
    assert max(diffs) < 1e-4, diffs
