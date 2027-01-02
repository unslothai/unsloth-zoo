# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Compiled eager-attention decoders must stay causal: the causal-mask removal applies only under SDPA / flash."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo.compiler import make_no_update_causal_mask

_CHILD = r'''
import contextlib, copy, importlib, io, json, sys
import torch
from transformers import AutoConfig
from unsloth_zoo.compiler import unsloth_compile_transformers

model_type, class_name, attn = sys.argv[1:4]
modeling = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
hooks = [c for c in vars(modeling).values() if isinstance(c, type) and "_update_causal_mask" in vars(c)]
if not hooks:
    print("@@@" + json.dumps({"skip": "no _update_causal_mask hook on this transformers"}))
    sys.exit(0)

cfg = AutoConfig.for_model(model_type)
for key, value in dict(
    vocab_size = 128, hidden_size = 32, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 4,
    intermediate_size = 64, ffn_dim = 64, word_embed_proj_dim = 32, n_layer = 2, n_head = 4, n_embd = 32,
).items():
    if hasattr(cfg, key):
        setattr(cfg, key, value)
for key in list(vars(cfg)):
    if "drop" in key and isinstance(getattr(cfg, key), float):
        setattr(cfg, key, 0.0)
cfg._attn_implementation = attn

torch.manual_seed(0)
model = getattr(modeling, class_name)(copy.deepcopy(cfg)).eval()
state = {k: v.clone() for k, v in model.state_dict().items()}
ids = torch.randint(3, 120, (1, 9), generator = torch.Generator().manual_seed(1))
changed = ids.clone()
changed[0, 8] = (changed[0, 8] + 7) % 120 + 3


def future_influence(m):
    with torch.no_grad():
        return (m(input_ids = ids).logits[:, :8] - m(input_ids = changed).logits[:, :8]).abs().max().item()


stock = future_influence(model)
originals = [c._update_causal_mask for c in hooks]
with contextlib.redirect_stdout(io.StringIO()):
    unsloth_compile_transformers(
        model_type = model_type, fast_lora_forwards = False, fullgraph = True,
        import_from_cache = False, disable = False, supports_sdpa = [None],
    )
compiled_model = getattr(modeling, class_name)(copy.deepcopy(cfg)).eval()
compiled_model.load_state_dict(state)
print("@@@" + json.dumps({
    "stock": stock,
    "compiled": future_influence(compiled_model),
    "patched": any(c._update_causal_mask is not o for c, o in zip(hooks, originals)),
}))
'''


@pytest.mark.parametrize(
    ("model_type", "class_name", "attn"),
    [
        pytest.param("bloom", "BloomForCausalLM", "eager", id = "bloom-eager"),
        pytest.param("opt", "OPTForCausalLM", "eager", id = "opt-eager"),
        pytest.param("stablelm", "StableLmForCausalLM", "eager", id = "stablelm-eager"),
        pytest.param("opt", "OPTForCausalLM", "sdpa", id = "opt-sdpa"),
    ],
)
def test_compiled_decoder_ignores_future_tokens(tmp_path, model_type, class_name, attn):
    pytest.importorskip(f"transformers.models.{model_type}.modeling_{model_type}")
    env = dict(os.environ)
    env.update(
        UNSLOTH_ALLOW_CPU = "1", UNSLOTH_ZOO_DISABLE_GPU_INIT = "1",
        UNSLOTH_COMPILE_DISABLE = "1", UNSLOTH_COMPILE_LOCATION = "unsloth_compiled_cache",
    )
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join(
        [repo_root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, model_type, class_name, attn],
        cwd = str(tmp_path), env = env, capture_output = True, text = True, timeout = 1800,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    line = [row for row in result.stdout.splitlines() if row.startswith("@@@")]
    assert line, result.stdout[-4000:] + result.stderr[-4000:]
    payload = json.loads(line[-1][3:])
    if "skip" in payload:
        pytest.skip(reason = f"transformers 5.x dropped this hook: {payload['skip']}")
    assert payload["stock"] < 1e-5, payload
    assert payload["compiled"] < 1e-5, payload
    if attn == "sdpa":
        # Removal must still engage so SDPA keeps the memory saving.
        assert payload["patched"], payload


LEFT, RIGHT, GAP, FULL = [0, 0, 1, 1], [1, 1, 0, 0], [1, 0, 1, 1], [1, 1, 1, 1]


START, LATER, IDS = torch.arange(4), torch.arange(4, 8), torch.zeros(2, 4)


@pytest.mark.parametrize("mask, rest, config, kept", [
    (torch.tensor([FULL, LEFT]), (), {}, True),
    (torch.tensor([FULL, GAP]), (), {}, True),
    (torch.zeros(2, 1, 4, 4), (), {}, True),
    (torch.ones(2, 8), (LATER,), {}, True),
    (None, (LATER,), {}, True),
    (None, (IDS, 4), {}, True),
    (torch.tensor([FULL, FULL]), (START, None, True), {}, True),
    (torch.tensor([FULL, FULL]), (START, SimpleNamespace(is_compileable = True)), {}, True),
    (torch.tensor([FULL, FULL]), (START,), dict(alibi = True), True),
    (torch.tensor([FULL, FULL]), (START,), dict(sliding_window = 3), True),
    (torch.tensor([FULL, FULL]), (START,), dict(sliding_window = 4), False),
    (torch.tensor([FULL, RIGHT]), (START, None, False), {}, False),
    (torch.tensor([FULL, FULL]), (), {}, False),
    (None, (START,), {}, False),
    (None, (IDS, 0), {}, False),
], ids = ["left", "gap", "4d", "chunk", "chunk-no-mask", "chunk-no-mask-length", "output-attentions", "static-cache",
          "alibi", "past-the-window", "in-the-window", "right", "full", "none", "none-length"])
def test_only_masks_that_change_the_answer_are_built(mask, rest, config, kept):
    class Model:
        training = False

        def _update_causal_mask(self, *args):
            return "built"

    model = Model()
    model.config = SimpleNamespace(_attn_implementation = "sdpa", **config)
    got = make_no_update_causal_mask(Model._update_causal_mask)(model, mask, IDS, *rest)
    assert got == ("built" if kept else None)


@pytest.mark.parametrize("attention", ["flash_attention_2", "flash_attention_3"])
@pytest.mark.parametrize("mask, kept", [
    (torch.tensor([FULL, LEFT]), True), (torch.tensor([FULL, RIGHT]), False), (torch.ones(2, 8), False), (None, False),
], ids = ["left", "right", "chunk", "none"])
def test_flash_attention_gets_the_2d_mask(attention, mask, kept):
    model = SimpleNamespace(config = SimpleNamespace(_attn_implementation = attention), training = False)
    got = make_no_update_causal_mask(lambda *args: "built")(model, mask, IDS, LATER)
    assert got is (mask if kept else None)


@pytest.fixture(params = ["Nemotron", "Olmoe"])
def patched_model(request, monkeypatch):
    import transformers
    torch.manual_seed(0)
    config = getattr(transformers, f"{request.param}Config")(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 4, max_position_embeddings = 64, attn_implementation = "sdpa",
    )
    model = getattr(transformers, f"{request.param}ForCausalLM")(config).eval()
    backbone = type(model.model)
    if not hasattr(backbone, "_update_causal_mask"):
        pytest.skip(reason = "transformers 5.x dropped this hook: masks are built outside the model class")
    monkeypatch.setattr(backbone, "_update_causal_mask", make_no_update_causal_mask(backbone._update_causal_mask))
    return model


def test_a_left_padded_row_answers_as_it_does_alone(patched_model):
    model, row = patched_model, torch.randint(3, 64, (1, 5))
    padded = torch.cat([torch.zeros(1, 7, dtype = torch.long), row], 1)
    mask = (padded != 0).long()
    options = dict(max_new_tokens = 8, do_sample = False, pad_token_id = 0, eos_token_id = None)
    with torch.no_grad():
        want, got = model(row).logits[:, -1], model(padded, attention_mask = mask).logits[:, -1]
    torch.testing.assert_close(got, want, atol = 1e-4, rtol = 1e-4)
    alone = model.generate(row, attention_mask = torch.ones_like(row), **options)
    assert model.generate(padded, attention_mask = mask, **options)[:, 12:].tolist() == alone[:, 5:].tolist()


@pytest.mark.parametrize("with_mask", [True, False])
def test_several_tokens_after_a_cache_read_the_whole_text(patched_model, with_mask):
    ids = torch.randint(3, 64, (2, 12))
    with torch.no_grad():
        want = patched_model(ids).logits[:, 8:]
        cache = patched_model(ids[:, :8], use_cache = True).past_key_values
        mask = torch.ones_like(ids) if with_mask else None
        got = patched_model(ids[:, 8:], attention_mask = mask, past_key_values = cache).logits
    torch.testing.assert_close(got, want, atol = 1e-4, rtol = 1e-4)


def test_a_compiled_model_has_no_graph_break(patched_model):
    ids = torch.randint(3, 64, (2, 12))
    run = torch.compile(lambda mask: patched_model.model(ids, attention_mask = mask)[0], backend = "eager", fullgraph = True)
    with torch.no_grad():
        want = patched_model.model(ids)[0]
        torch.testing.assert_close(run(torch.ones_like(ids)), want, atol = 1e-4, rtol = 1e-4)
