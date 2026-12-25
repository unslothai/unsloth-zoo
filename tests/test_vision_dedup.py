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

"""vision_dedup on tiny VLMs: dedup matches per-row logprobs/grads; kill switch and dropout gate disable it."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
from PIL import Image, ImageDraw  # noqa: E402

from unsloth_zoo import vision_dedup  # noqa: E402

MODELS = {
    "gemma3": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
    "qwen2_5_vl": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
}
G = 4


def _load(key):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    try:
        proc = AutoProcessor.from_pretrained(MODELS[key])
        model = AutoModelForImageTextToText.from_pretrained(MODELS[key], dtype = torch.float32)
    except Exception as e:  # offline without the cached tiny repo
        pytest.skip(f"{MODELS[key]} unavailable: {e}")
    return proc, model


def _tower(model):
    for name, module in model.named_modules():
        if "language_model" in name:
            continue
        if name.endswith("vision_tower") or name.endswith("visual"):
            return module
    raise AssertionError("no vision tower")


def _batch(proc, prompts = 2):
    images, texts = [], []
    for p in range(prompts):
        img = Image.new("RGB", (64, 64), (255, 40 + 100 * p, 255))
        ImageDraw.Draw(img).text((4, 20), f"{p + 2}+{p + 5}", fill = (0, 0, 0))
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Sum {p}?"}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt = True)
        for g in range(G):
            images.append([img])
            texts.append(prompt + " answer" * (g + 1) + f" {g}")
    tok = getattr(proc, "tokenizer", proc)
    tok.padding_side = "right"
    return proc(text = texts, images = images, padding = True, return_tensors = "pt")


def _logps(model, inputs, positions = 32):
    # Head in position slices: whole-batch logits over Gemma 3's 262k vocab peak at 7 GB, too much for a 16 GB CI runner.
    base = model.get_base_model()
    head, hidden = base.get_output_embeddings(), []
    handle = base.model.register_forward_hook(lambda m, a, o: hidden.append(o.last_hidden_state))
    try:
        model(**inputs, logits_to_keep = 1)
    finally:
        handle.remove()
    (hidden,), target = hidden, inputs["input_ids"][:, 1:]

    def score(h, t):
        return torch.log_softmax(head(h).float(), -1).gather(-1, t.unsqueeze(-1)).squeeze(-1)

    lp = torch.cat([checkpoint(score, h, t, use_reentrant = False)
                    for h, t in zip(hidden[:, :-1].split(positions, 1), target.split(positions, 1))], 1)
    return lp * inputs["attention_mask"][:, 1:]


def _run(model, inputs, tower, monkeypatch, enabled):
    monkeypatch.setenv("UNSLOTH_GRPO_IMAGE_DEDUP", "1" if enabled else "0")
    seen = []
    handle = tower.register_forward_pre_hook(
        lambda m, a, k: seen.append(
            int(k["grid_thw"].shape[0]) if k.get("grid_thw", None) is not None
            else int((k.get("pixel_values", a[0] if a else None)).shape[0])
        ),
        with_kwargs = True,
    )
    try:
        model.zero_grad(set_to_none = True)
        lp = _logps(model, inputs)
        lp.sum().backward()
    finally:
        handle.remove()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return lp.detach(), grads, seen


def _peft(model, key, vision_lora, dropout = 0.0):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    if vision_lora:
        target = "all-linear"
    else:
        target = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    cfg = LoraConfig(r = 4, lora_alpha = 8, lora_dropout = dropout, target_modules = target,
                     init_lora_weights = False)
    return get_peft_model(model, cfg)


@pytest.mark.parametrize("key", list(MODELS))
@pytest.mark.parametrize("vision_lora", [False, True], ids = ["tower_frozen", "tower_lora"])
def test_dedup_parity_and_engagement(key, vision_lora, monkeypatch):
    proc, model = _load(key)
    model = _peft(model, key, vision_lora)
    model.train()
    inputs = _batch(proc)
    tower = _tower(model)
    assert vision_dedup.install_image_dedup(model) == 1
    assert vision_dedup.install_image_dedup(model) == 0  # idempotent

    lp_base, g_base, seen_base = _run(model, inputs, tower, monkeypatch, enabled = False)
    # First engaged call per module also encodes in full once, to self-check the mapping.
    v0 = vision_dedup.DEDUP_STATS["verified"]
    _, _, seen_first = _run(model, inputs, tower, monkeypatch, enabled = True)
    assert vision_dedup.DEDUP_STATS["verified"] == v0 + 1 and sorted(seen_first) == [2, 2 * G], seen_first
    before = dict(vision_dedup.DEDUP_STATS)
    lp_head, g_head, seen_head = _run(model, inputs, tower, monkeypatch, enabled = True)
    after = dict(vision_dedup.DEDUP_STATS)

    assert sum(seen_base) == 2 * G, seen_base     # kill switch: every row encoded
    assert sum(seen_head) == 2, seen_head         # one encode per distinct image
    assert after["deduped_calls"] - before["deduped_calls"] == 1
    assert after["fallbacks"] == before["fallbacks"]

    assert g_base.keys() == g_head.keys() and len(g_base) > 0
    if vision_lora:
        assert any("lora" in n and ("vision" in n or "visual" in n) for n in g_head), "no vision LoRA grads"
    lp_diff = (lp_head - lp_base).abs().max().item()
    g_diff = max(((g_head[n] - g_base[n]).abs().max() / g_base[n].abs().max().clamp_min(1e-12)).item() for n in g_base)
    bitwise = torch.equal(lp_head, lp_base) and all(torch.equal(g_head[n], g_base[n]) for n in g_base)
    print(f"[vision_dedup] {key} {'tower_lora' if vision_lora else 'tower_frozen'}: logp max|d| = {lp_diff:.3e}, "
          f"grad max|d|/max|g| = {g_diff:.3e}, bitwise = {bitwise}")
    torch.testing.assert_close(lp_head, lp_base, rtol = 1e-5, atol = 1e-5)
    for n in g_base:
        torch.testing.assert_close(g_head[n], g_base[n], rtol = 1e-4, atol = 1e-5, msg = lambda m: f"{n}: {m}")


@pytest.mark.parametrize("key", list(MODELS))
def test_dropout_gate(key, monkeypatch):
    """Vision LoRA dropout in train mode draws per row: no dedup. In eval mode it is inert: dedup."""
    proc, model = _load(key)
    model = _peft(model, key, vision_lora = True, dropout = 0.1)
    inputs = _batch(proc)
    vision_dedup.install_image_dedup(model)
    model.train()
    monkeypatch.setenv("UNSLOTH_GRPO_IMAGE_DEDUP", "1")
    monkeypatch.setenv("UNSLOTH_GRPO_IMAGE_DEDUP_VERIFY", "0")
    before = vision_dedup.DEDUP_STATS["deduped_calls"]
    with torch.no_grad():
        model(**inputs, logits_to_keep = 1)
    assert vision_dedup.DEDUP_STATS["deduped_calls"] == before  # gated in train mode
    model.eval()
    with torch.no_grad():
        model(**inputs, logits_to_keep = 1)
    assert vision_dedup.DEDUP_STATS["deduped_calls"] == before + 1


@pytest.mark.parametrize("key", list(MODELS))
def test_single_distinct_image_encodes_two(key, monkeypatch):
    """One distinct image is encoded at batch 2, not 1, and logprobs still match."""
    proc, model = _load(key)
    model = _peft(model, key, vision_lora = False)
    model.train()
    inputs = _batch(proc, prompts = 1)
    tower = _tower(model)
    vision_dedup.install_image_dedup(model)
    monkeypatch.setenv("UNSLOTH_GRPO_IMAGE_DEDUP_VERIFY", "0")
    lp_base, _, seen_base = _run(model, inputs, tower, monkeypatch, enabled = False)
    lp_head, _, seen_head = _run(model, inputs, tower, monkeypatch, enabled = True)
    assert sum(seen_base) == G and sum(seen_head) == 2, (seen_base, seen_head)
    torch.testing.assert_close(lp_head, lp_base, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("key", list(MODELS))
def test_lone_image_is_paired_on_request(key, monkeypatch):
    """pair_lone_images: an image on its own is encoded at batch 2 as well (grid layouts), with the same logprobs."""
    proc, model = _load(key)
    model = _peft(model, key, vision_lora = False)
    model.train()
    img = Image.new("RGB", (64, 64), (255, 40, 255))
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Sum?"}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt = True)
    inputs = proc(text = [prompt + " answer 1"], images = [[img]], return_tensors = "pt")
    tower = _tower(model)
    vision_dedup.install_image_dedup(model)
    calls = vision_dedup.DEDUP_STATS["deduped_calls"]
    lp_one, grads_one, seen_one = _run(model, inputs, tower, monkeypatch, enabled = True)
    assert vision_dedup.pair_lone_images(model) == 1
    lp_pair, grads_pair, seen_pair = _run(model, inputs, tower, monkeypatch, enabled = True)
    paired = "image_grid_thw" in inputs
    assert sum(seen_one) == 1 and sum(seen_pair) == (2 if paired else 1), (seen_one, seen_pair)
    torch.testing.assert_close(lp_pair, lp_one, rtol = 1e-5, atol = 1e-5)
    for name in grads_one:
        torch.testing.assert_close(grads_pair[name], grads_one[name], rtol = 1e-4, atol = 1e-6)
    # Nothing was deduplicated, and the kill switch still wins.
    assert vision_dedup.DEDUP_STATS["deduped_calls"] == calls
    _, _, seen_off = _run(model, inputs, tower, monkeypatch, enabled = False)
    assert sum(seen_off) == 1


def test_self_check_catches_a_wrong_mapping():
    """The first-use self-check is structural: batch-size noise passes, swapped images do not."""
    torch.manual_seed(0)
    full = torch.randn(2, 16).repeat_interleave(2, 0)  # images [a, a, b, b]
    inverse = [0, 0, 1, 1]
    noisy = full + 0.1 * torch.randn_like(full)
    assert vision_dedup._outputs_mismatch(noisy, full, inverse) is None
    swapped = full[[2, 3, 0, 1]]
    assert vision_dedup._outputs_mismatch(swapped, full, inverse) is not None


@pytest.mark.parametrize("key", list(MODELS))
def test_wrapper_keeps_signature_and_generate_runs(key, monkeypatch):
    # transformers >= 5.23 generate pops encoder inputs by get_image_features' signature.
    import inspect
    proc, model = _load(key)
    owners = vision_dedup._image_modules(model)
    before = [inspect.signature(m.get_image_features) for m in owners]
    assert vision_dedup.install_image_dedup(model) == len(owners) > 0
    assert [inspect.signature(m.get_image_features) for m in owners] == before
    inputs = _batch(proc, prompts = 1)
    tok = getattr(proc, "tokenizer", proc)
    tok.padding_side = "left"
    inputs = proc(text = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Hi"}]}], add_generation_prompt = True)],
                  images = [[Image.new("RGB", (64, 64), (200, 30, 30))]], return_tensors = "pt")
    out = model.generate(**inputs, max_new_tokens = 2, do_sample = False)
    assert out.shape[1] == inputs["input_ids"].shape[1] + 2


def _tiny_config_default_model(key):
    text = dict(vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
                num_attention_heads = 2, num_key_value_heads = 2, head_dim = 8)
    vision = dict(hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
                  image_size = 16, patch_size = 4)
    if key == "ministral3":
        from transformers import Mistral3Config, Mistral3ForConditionalGeneration
        return Mistral3ForConditionalGeneration(Mistral3Config(
            text_config = dict(text, model_type = "mistral"), image_token_index = 5, spatial_merge_size = 2,
            vision_config = dict(vision, model_type = "pixtral", head_dim = 8)))
    from transformers import LlavaConfig, LlavaForConditionalGeneration
    return LlavaForConditionalGeneration(LlavaConfig(
        text_config = dict(text, model_type = "llama"), image_token_index = 5, vision_feature_layer = -1,
        vision_config = dict(vision, model_type = "clip_vision_model", projection_dim = 16)))


@pytest.mark.parametrize("key", ["ministral3", "llava"])
def test_vision_feature_layer_from_the_config(key, monkeypatch):
    """transformers fills vision_feature_layer by keyword for these: sharing an image raised "multiple values"."""
    torch.manual_seed(0)
    model = _tiny_config_default_model(key).eval()
    pixels = torch.randn(3, 3, 16, 16)[[0, 1, 0, 2, 1]]
    if key == "ministral3":  # one packed sequence of images with different sizes
        sizes = torch.tensor([[16, 16], [16, 8], [16, 16], [8, 16], [16, 8]])
        for row, (h, w) in zip(pixels, sizes.tolist()):
            row[:, h:], row[:, :, w:] = 0, 0
        tokens, extra = (sizes // 8).prod(-1).tolist(), {"image_sizes": sizes}
    else:
        tokens, extra = [16] * 5, {}
    ids = torch.tensor([[1] + [5] * t + [8 + i] * (17 - t) for i, t in enumerate(tokens)])
    batch = dict(input_ids = ids, attention_mask = torch.ones_like(ids), pixel_values = pixels, **extra)

    def run():
        model.zero_grad(set_to_none = True)
        logits = model(**batch).logits
        logits.square().sum().backward()
        return logits.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    plain, plain_grads = run()
    assert any("vision_tower" in name for name in plain_grads)
    assert vision_dedup.install_image_dedup(model) == 1
    before = dict(vision_dedup.DEDUP_STATS)
    for _ in range(2):  # the first shared call is also the self-check
        shared, shared_grads = run()
        torch.testing.assert_close(shared, plain, atol = 1e-5, rtol = 1e-5)
        assert shared_grads.keys() == plain_grads.keys()
        for name, grad in plain_grads.items():
            torch.testing.assert_close(shared_grads[name], grad, atol = 1e-4, rtol = 1e-4, msg = name)
    assert vision_dedup.DEDUP_STATS["fallbacks"] == before["fallbacks"]
    assert vision_dedup.DEDUP_STATS["deduped_calls"] == before["deduped_calls"] + 2
    assert vision_dedup.DEDUP_STATS["images_encoded"] == before["images_encoded"] + 6


def test_kill_switch_skips_install(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_IMAGE_DEDUP", "0")
    _, model = _load("qwen2_5_vl")
    assert vision_dedup.install_image_dedup(model) == 0
    assert all(not m.__dict__.get(vision_dedup._INSTALLED, False) for m in vision_dedup._image_modules(model))


def test_collective_sharded_forwards_never_dedup(monkeypatch):
    # Resharding FSDP2 towers all-gather per forward; rank-local extra forwards would hang.
    import unsloth_zoo.rl_replacements as rr
    _, model = _load("qwen2_5_vl")
    monkeypatch.setattr(rr, "grpo_forwards_are_collective", lambda m: True)
    assert vision_dedup.install_image_dedup(model) == 0
    monkeypatch.setattr(rr, "grpo_forwards_are_collective", lambda m: False)
    proc, model = _load("qwen2_5_vl")
    assert vision_dedup.install_image_dedup(model) > 0
    inputs = _batch(proc)
    tower = _tower(model)
    calls = []
    hook = tower.register_forward_hook(lambda m, a, o: calls.append(1))
    monkeypatch.setattr(rr, "grpo_forwards_are_collective", lambda m: True)
    with torch.no_grad():
        model(**inputs)
    hook.remove()
    assert len(calls) == 1  # one per-row encode, no self-check forward
    assert not any(m.__dict__.get(vision_dedup._VERIFIED, False) for m in vision_dedup._image_modules(model))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_block_expand_backward_sums_half_copies_without_overflow(dtype):
    # Four copies of one row with finite fp16 grads whose running sum passes 65504 but whose total is 0.
    src = torch.ones(1, 3, dtype = dtype, requires_grad = True)
    out = vision_dedup._BlockExpand.apply(src, torch.zeros(4, dtype = torch.long), [(0, 1, [0, 1, 2, 3])])
    grad = torch.tensor([40000.0, 40000.0, -40000.0, -40000.0]).repeat_interleave(3).view(4, 3).to(dtype)
    out.backward(grad)
    assert src.grad.dtype == dtype
    assert torch.isfinite(src.grad).all() and src.grad.abs().max().item() == 0
    # Exact for representable sums: two copies of 1 and 2**-11 (fp16 ulp below 2 is 2**-10).
    src2 = torch.ones(1, 1, dtype = dtype, requires_grad = True)
    out2 = vision_dedup._BlockExpand.apply(src2, torch.zeros(3, dtype = torch.long), [(0, 1, [0, 1, 2])])
    out2.backward(torch.tensor([[1.0], [2.0 ** -11], [2.0 ** -11]], dtype = dtype))
    assert src2.grad.item() == float(torch.tensor(1.0 + 2.0 ** -10, dtype = dtype))


def test_zero3_partitioned_towers_never_dedup(monkeypatch):
    # ZeRO-3 all-gathers each forward, so a self-check on only some ranks would hang the rest.
    import unsloth_zoo.temporary_patches.utils as tp
    monkeypatch.setattr(tp, "zero3_partitioned_training", lambda: True)
    _, model = _load("qwen2_5_vl")
    assert vision_dedup.install_image_dedup(model) == 0
    monkeypatch.setattr(tp, "zero3_partitioned_training", lambda: False)
    proc, model = _load("qwen2_5_vl")
    assert vision_dedup.install_image_dedup(model) > 0
    inputs = _batch(proc)
    tower = _tower(model)
    calls = []
    hook = tower.register_forward_hook(lambda m, a, o: calls.append(1))
    monkeypatch.setattr(tp, "zero3_partitioned_training", lambda: True)
    with torch.no_grad():
        model(**inputs)
    hook.remove()
    assert len(calls) == 1  # one per-row encode, no self-check forward
    assert not any(m.__dict__.get(vision_dedup._VERIFIED, False) for m in vision_dedup._image_modules(model))


def test_ds_id_parameters_never_dedup():
    # A tower whose parameters carry DeepSpeed ZeRO-3 ids stands down even without a live HF config.
    _, model = _load("qwen2_5_vl")
    for p in model.parameters():
        p.ds_id = 0
    assert vision_dedup.install_image_dedup(model) == 0


def test_tower_sharded_after_install_never_self_checks(tmp_path):
    # Sharding after install: wrapper sees DTensor params; per-row encode, never self-check.
    import torch.distributed as dist
    try:
        from torch.distributed.fsdp import fully_shard
    except ImportError:
        pytest.skip("fully_shard needs torch >= 2.6")
    proc, model = _load("qwen2_5_vl")
    assert vision_dedup.install_image_dedup(model) > 0
    inputs = _batch(proc)
    tower = _tower(model)
    started = False
    if not dist.is_initialized():
        dist.init_process_group("gloo", init_method = f"file://{tmp_path / 'pg'}", rank = 0, world_size = 1)
        started = True
    try:
        fully_shard(tower)
        calls = []
        hook = tower.register_forward_hook(lambda m, a, o: calls.append(1))
        with torch.no_grad():
            model(**inputs)
        hook.remove()
    finally:
        if started:
            dist.destroy_process_group()
    assert len(calls) == 1
    assert not any(m.__dict__.get(vision_dedup._VERIFIED, False) for m in vision_dedup._image_modules(model))


def test_drop_path_layers_count_as_stochastic():
    # Stochastic depth draws per sample: two equal images get different features in training mode.
    class DropPath(torch.nn.Module):
        def __init__(self, drop_prob):
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            return x

    tower = torch.nn.Sequential(torch.nn.Linear(4, 4), DropPath(0.1)).train()
    assert vision_dedup._stochastic_vision(tower)
    tower.eval()
    assert not vision_dedup._stochastic_vision(tower)
    quiet = torch.nn.Sequential(torch.nn.Linear(4, 4), DropPath(0.0)).train()
    assert not vision_dedup._stochastic_vision(quiet)


def test_sharding_a_child_after_the_first_probe_is_seen():
    # Cached on the first parameter: sharding a later child leaves a stale False; ranks desync.
    import pathlib
    import unsloth_zoo.vision_dedup as vision_dedup
    assert pathlib.Path(vision_dedup.__file__).resolve().is_relative_to(pathlib.Path(__file__).resolve().parents[1])
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    assert vision_dedup._sharded_parameters(model) is False
    model[1].weight.ds_id = 1   # ZeRO-3 marker on the child only; the first parameter is untouched
    assert vision_dedup._sharded_parameters(model) is True


def test_install_keeps_model_picklable():
    # The probe cached a weakref in module.__dict__, so torch.save(model) raised after install.
    import io
    import pathlib
    import unsloth_zoo.vision_dedup as vision_dedup
    assert pathlib.Path(vision_dedup.__file__).resolve().is_relative_to(pathlib.Path(__file__).resolve().parents[1])
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    vision_dedup.install_image_dedup(model)
    assert vision_dedup._sharded_parameters(model) is False
    torch.save(model, io.BytesIO())
