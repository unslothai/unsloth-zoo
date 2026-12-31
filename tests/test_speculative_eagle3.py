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

import importlib.metadata
import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")

from datasets import Dataset  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from unsloth_zoo.speculative.capture import run_frozen_target  # noqa: E402
from unsloth_zoo.speculative.eagle3 import (  # noqa: E402
    Eagle3TrainingArguments,
    UnslothEagle3Trainer,
    _aux_capture_ids,
    aux_hidden_states,
    build_eagle3_drafter,
    build_eagle3_vocab_map,
    eagle3_chunked_loss,
    eagle3_loss,
    eagle3_supported,
    load_eagle3_drafter,
    save_eagle3_drafter,
)

VOCAB = 300
LAYERS = 8
DRAFT_VOCAB = 64


def _target(seed = 0):
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size = VOCAB, hidden_size = 64, intermediate_size = 128, num_hidden_layers = LAYERS,
                      num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 256)
    cfg._attn_implementation = "eager"
    return Qwen3ForCausalLM(cfg).eval()


def _drafter(target, seed = 1):
    gen = torch.Generator().manual_seed(seed)
    d2t, t2d = build_eagle3_vocab_map([torch.randint(0, VOCAB, (2000,), generator = gen).tolist()], VOCAB, DRAFT_VOCAB)
    drafter = build_eagle3_drafter(target, d2t, t2d)
    with torch.no_grad():
        for p in drafter.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator = gen))
    return drafter.eval()


def _aux(target, drafter, ids, mask = None):
    cap = run_frozen_target(target, ids, attention_mask = mask, layer_ids = _aux_capture_ids(drafter.aux_layer_ids, LAYERS))
    return aux_hidden_states(cap, drafter.aux_layer_ids), cap


def _speculators():
    root = os.path.join(os.environ.get("WORKSPACE", ""), "speculators")
    if not os.path.isdir(os.path.join(root, "src", "speculators")):
        pytest.skip("vllm-project/speculators checkout not found")
    version = importlib.metadata.version
    importlib.metadata.version = lambda n: "0.0.0" if n == "speculators" else version(n)
    for p in (os.path.join(root, "src"), os.path.join(root, "hs_connectors", "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        from speculators.config import SpeculatorsConfig, VerifierConfig
        from speculators.losses import resolve_loss_config
        from speculators.models.eagle3 import Eagle3DraftModel, Eagle3SpeculatorConfig
        from speculators.proposals.greedy import GreedyTokenProposalConfig
    except Exception as e:
        pytest.skip(f"speculators import failed: {e}")
    finally:
        importlib.metadata.version = version
    return {
        "SpeculatorsConfig": SpeculatorsConfig, "VerifierConfig": VerifierConfig,
        "resolve_loss_config": resolve_loss_config, "Eagle3DraftModel": Eagle3DraftModel,
        "Eagle3SpeculatorConfig": Eagle3SpeculatorConfig, "GreedyTokenProposalConfig": GreedyTokenProposalConfig,
    }


def test_supported_targets():
    assert eagle3_supported(Qwen3Config())[0]
    from transformers import Gemma3TextConfig, LlamaConfig
    assert eagle3_supported(LlamaConfig())[0]
    ok, reason = eagle3_supported(Gemma3TextConfig())
    assert not ok and "gemma3" in reason


def test_vocab_map_matches_speculators_rule():
    d2t, t2d = build_eagle3_vocab_map([[5, 5, 5, 9, 9, 2, 7]], target_vocab_size = 20, draft_vocab_size = 6)
    # top by count (5, 9), ties by id (2, 7), then the lowest unused ids (0, 1); sorted.
    chosen = (d2t + torch.arange(6)).tolist()
    assert chosen == [0, 1, 2, 5, 7, 9]
    assert t2d.sum() == 6 and t2d[chosen].all()
    d2t, t2d = build_eagle3_vocab_map([[1]], target_vocab_size = 4, draft_vocab_size = 32000)
    assert d2t.tolist() == [0, 0, 0, 0] and t2d.all()


def test_aux_ids_are_layer_inputs():
    target = _target()
    ids = torch.randint(0, VOCAB, (1, 12))
    cap = run_frozen_target(target, ids, layer_ids = list(range(LAYERS)))
    with torch.no_grad():
        ref = target(ids, output_hidden_states = True).hidden_states
    for k in range(1, LAYERS):
        # hidden_states[k] is the residual stream entering layer k (vLLM / llama.cpp aux id k).
        assert torch.allclose(cap[k - 1], ref[k], atol = 1e-6)


def test_forward_and_loss_match_speculators():
    spec = _speculators()
    target = _target()
    drafter = _drafter(target)
    ids = torch.randint(0, VOCAB, (1, 20))
    aux, _ = _aux(target, drafter, ids)
    cap = run_frozen_target(target, ids, layer_ids = [LAYERS - 1])
    from transformers import LlamaConfig
    layer = drafter.config.to_dict()
    layer.pop("model_type", None)
    lcfg = LlamaConfig(**layer)
    lcfg._attn_implementation = "eager"
    cfg = spec["Eagle3SpeculatorConfig"](
        transformer_layer_config = lcfg, draft_vocab_size = DRAFT_VOCAB, norm_before_residual = False,
        eagle_aux_hidden_state_layer_ids = drafter.aux_layer_ids,
        speculators_config = spec["SpeculatorsConfig"](
            algorithm = "eagle3", default_proposal_method = "greedy",
            proposal_methods = [spec["GreedyTokenProposalConfig"](speculative_tokens = 3)],
            verifier = spec["VerifierConfig"](name_or_path = None, architectures = [])))
    ref = spec["Eagle3DraftModel"](cfg).eval()
    state = {k: v for k, v in drafter.state_dict().items() if not k.startswith("rotary_emb.")}
    state["embed_tokens.weight"] = target.model.embed_tokens.weight.detach()
    ref.load_state_dict(state, strict = False)
    with torch.no_grad():
        ref.verifier_norm.weight.copy_(target.model.norm.weight)
        ref.verifier_lm_head.weight.copy_(target.lm_head.weight[drafter.t2d])
    loss_mask = torch.zeros(1, 20, dtype = torch.bool)
    loss_mask[:, 6:] = True
    seen = []
    hook = ref.lm_head.register_forward_hook(lambda m, a, o: seen.append(o))
    with torch.no_grad():
        _, ref_loss, metrics = ref(
            hidden_states = aux[:, :-1], input_ids = ids[:, 1:], document_ids = torch.zeros(1, 19, dtype = torch.long),
            position_ids = torch.arange(1, 20).unsqueeze(0), ttt_steps = 3, loss_mask = loss_mask[:, 1:],
            verifier_last_hidden_states = cap[LAYERS - 1][:, 1:],
            loss_config = spec["resolve_loss_config"]("kl_div", "eager"))
        ours = drafter.forward_train(aux, ids, None, 3)
        teacher = drafter.target_logits(cap["final"][:, 1:], target.lm_head.weight)
        our_loss, stats = eagle3_loss(ours, teacher, loss_mask[:, 1:])
    hook.remove()
    for k in range(3):
        assert torch.allclose(ours[k], seen[k], atol = 1e-5)
    assert abs(float(our_loss) - float(ref_loss)) < 1e-5
    for k in range(3):
        assert abs(stats["acc"][k] - float(metrics[f"full_acc_{k}_sum"] / metrics[f"full_acc_{k}_total"])) < 1e-5


def test_training_rows_equal_incremental_drafting():
    """Teacher forcing on the drafter's own drafts reproduces draft_greedy step by step."""
    target = _target()
    drafter = _drafter(target)
    prompt = torch.randint(0, VOCAB, (1, 10))
    anchor = prompt.shape[1] - 1
    aux, _ = _aux(target, drafter, prompt)
    drafts = drafter.draft_greedy(aux, prompt, anchor = anchor, num_steps = 3)
    seq = torch.cat([prompt, drafts], dim = 1)
    aux_seq, _ = _aux(target, drafter, seq)
    with torch.no_grad():
        steps = drafter.forward_train(aux_seq, seq, None, 3)
    for k in range(3):
        draft_id = steps[k][0, anchor - 1].argmax(-1)
        assert drafter.draft_to_target(draft_id).item() == drafts[0, k].item()


def test_rows_never_see_the_future_or_padding():
    target = _target()
    drafter = _drafter(target)
    ids = torch.randint(0, VOCAB, (1, 16))
    aux, _ = _aux(target, drafter, ids)
    with torch.no_grad():
        base = drafter.forward_train(aux, ids, None, 3)
        changed = ids.clone()
        changed[0, 12:] = (changed[0, 12:] + 1) % VOCAB
        aux2, _ = _aux(target, drafter, changed)
        moved = drafter.forward_train(aux2, changed, None, 3)
    # Step k row t reads tokens up to t + 1 + k: rows with t + 1 + k < 12 are unchanged.
    for k in range(3):
        last = 12 - 1 - k
        assert torch.allclose(base[k][:, :last], moved[k][:, :last], atol = 1e-5)
    padded = torch.cat([ids, torch.zeros(1, 5, dtype = torch.long)], dim = 1)
    mask = torch.cat([torch.ones(1, 16), torch.zeros(1, 5)], dim = 1).long()
    aux3, _ = _aux(target, drafter, padded, mask)
    with torch.no_grad():
        pad_out = drafter.forward_train(aux3, padded, mask, 3)
    for k in range(3):
        assert torch.allclose(base[k][:, :15 - k], pad_out[k][:, :15 - k], atol = 1e-5)


def test_trainer_moves_only_the_drafter(tmp_path):
    target = _target()
    drafter = _drafter(target).train()
    before_target = {k: v.clone() for k, v in target.state_dict().items()}
    before = {k: v.clone() for k, v in drafter.state_dict().items()}
    rows = [{"input_ids": torch.randint(0, VOCAB, (24,)).tolist()} for _ in range(8)]
    for r in rows:
        r["labels"] = [-100] * 6 + r["input_ids"][6:]

    class Tok:
        pad_token_id = 0
        eos_token_id = 0

    args = Eagle3TrainingArguments(output_dir = str(tmp_path / "out"), per_device_train_batch_size = 4, max_steps = 3,
                                   learning_rate = 1e-2, report_to = "none", save_strategy = "no", logging_steps = 1,
                                   use_cpu = True)
    trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args,
                                   train_dataset = Dataset.from_list(rows), processing_class = Tok())
    trainer.train()
    after = drafter.state_dict()
    assert not torch.equal(before["fc.weight"], after["fc.weight"])
    assert not torch.equal(before["layers.0.self_attn.q_proj.weight"], after["layers.0.self_attn.q_proj.weight"])
    assert torch.equal(before["lm_head.weight"], after["lm_head.weight"])
    assert torch.equal(before["d2t"], after["d2t"])
    for k, v in target.state_dict().items():
        assert torch.equal(v, before_target[k]), k
    logged = [h for h in trainer.state.log_history if "eagle3_loss_0" in h]
    assert logged and all(f"eagle3_acc_{k}" in logged[0] for k in range(3))


def test_save_load_round_trip_and_config_contract(tmp_path):
    target = _target()
    drafter = _drafter(target)
    out = tmp_path / "eagle3"
    save_eagle3_drafter(str(out), drafter, "org/fine-tuned-model", speculative_tokens = 3, dtype = torch.float32)
    config = json.loads((out / "config.json").read_text())
    # Fields vLLM's SpeculatorsConfig.validate_speculators_config and update_eagle3 read.
    assert config["speculators_model_type"] == "eagle3"
    assert config["speculators_config"]["proposal_methods"][0]["speculative_tokens"] == 3
    assert config["speculators_config"]["verifier"]["name_or_path"] == "org/fine-tuned-model"
    assert config["transformer_layer_config"]["model_type"] == "llama"
    assert config["transformer_layer_config"]["num_hidden_layers"] == 1
    assert config["draft_vocab_size"] == DRAFT_VOCAB
    assert config["norm_before_residual"] is False and config["norm_before_fc"] is False
    assert config["fc_norm"] is False and config["norm_output"] is False
    assert config["eagle_aux_hidden_state_layer_ids"] == drafter.aux_layer_ids
    from safetensors.torch import load_file
    names = set(load_file(str(out / "model.safetensors")))
    assert "embed_tokens.weight" not in names and {"fc.weight", "lm_head.weight", "d2t", "t2d"} <= names
    loaded = load_eagle3_drafter(str(out), target).eval()
    ids = torch.randint(0, VOCAB, (1, 12))
    aux, _ = _aux(target, drafter, ids)
    with torch.no_grad():
        a, b = drafter.forward_train(aux, ids, None, 2), loaded.forward_train(aux, ids, None, 2)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    try:
        from vllm.transformers_utils.configs.speculators.base import SpeculatorsConfig
    except Exception:
        return
    SpeculatorsConfig.validate_speculators_config(config)
    vllm_cfg = SpeculatorsConfig.extract_transformers_pre_trained_config(json.loads(json.dumps(config)))
    assert vllm_cfg["architectures"] == ["Eagle3LlamaForCausalLM"] and vllm_cfg["norm_before_residual"] is False


def test_chunked_loss_equals_full_loss_and_gradients():
    """The trainer's chunked, supervised-rows-only loss is the same objective as `eagle3_loss`."""
    target = _target()
    from unsloth_zoo.speculative.capture import resolve_text_parts
    lm = resolve_text_parts(target)["lm_head"].weight
    ids = torch.randint(0, VOCAB, (2, 24))
    mask = torch.ones(2, 24, dtype = torch.long)
    mask[1, 18:] = 0
    labels = ids.clone()
    labels[:, :6] = -100
    loss_mask = (labels[:, 1:] != -100) & mask[:, 1:].bool()
    import copy
    base = _drafter(target).train()
    results = []
    for chunked in (False, True):
        drafter = copy.deepcopy(base)
        aux, cap = _aux(target, drafter, ids, mask)
        if chunked:
            hidden = drafter.forward_train(aux, ids, mask, 3, return_hidden = True)
            loss, stats = eagle3_chunked_loss(drafter, hidden, cap["final"][:, 1:], lm, loss_mask, chunk_rows = 7)
        else:
            logits = drafter.forward_train(aux, ids, mask, 3)
            teacher = drafter.target_logits(cap["final"][:, 1:], lm)
            loss, stats = eagle3_loss(logits, teacher.to(logits[0].dtype), loss_mask)
        loss.backward()
        grads = {n: p.grad.clone() for n, p in drafter.named_parameters() if p.grad is not None}
        results.append((loss.detach(), stats, grads))
    (l0, s0, g0), (l1, s1, g1) = results
    assert torch.allclose(l0, l1, rtol = 1e-5, atol = 1e-6)
    assert s0["count"] == s1["count"]
    assert all(abs(a - b) < 1e-6 for a, b in zip(s0["acc"], s1["acc"]))
    assert g0.keys() == g1.keys() and g0
    for name in g0:
        assert torch.allclose(g0[name], g1[name], rtol = 1e-4, atol = 1e-6), name


def test_training_goes_through_the_drafter_forward(tmp_path):
    """DDP / FSDP reduce gradients only for calls through forward(); compute_loss must use it."""
    target = _target()
    drafter = _drafter(target).train()
    calls = []
    real = drafter.forward_train
    drafter.forward_train = lambda *a, **k: calls.append(1) or real(*a, **k)
    forwards = []
    hook = drafter.register_forward_pre_hook(lambda module, args: forwards.append(1))
    args = Eagle3TrainingArguments(output_dir = str(tmp_path), report_to = "none", use_cpu = True, save_strategy = "no")
    ids = torch.randint(0, VOCAB, (2, 16))
    trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args,
                                   train_dataset = Dataset.from_list([{"input_ids": ids[0].tolist()}]))
    trainer.compute_loss(drafter, {"input_ids": ids, "labels": ids, "attention_mask": torch.ones_like(ids)})
    hook.remove()
    assert forwards == [1] and calls == [1]


def test_default_ddp_reduces_the_loss_only_parameters(tmp_path):
    """Trainer wraps the module in DDP(find_unused_parameters=True); norm.weight, used only by the loss, must be in
    forward()'s output graph or backward raises "mark a variable ready only once"."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    target = _target()
    drafter = _drafter(target).train()
    args = Eagle3TrainingArguments(output_dir = str(tmp_path), report_to = "none", use_cpu = True, save_strategy = "no")
    ids = torch.randint(0, VOCAB, (2, 16))
    trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args,
                                   train_dataset = Dataset.from_list([{"input_ids": ids[0].tolist()}]))
    dist.init_process_group("gloo", store = dist.HashStore(), rank = 0, world_size = 1)
    try:
        ddp = DistributedDataParallel(drafter, find_unused_parameters = True)
        trainer.compute_loss(ddp, {"input_ids": ids, "labels": ids, "attention_mask": torch.ones_like(ids)}).backward()
    finally:
        dist.destroy_process_group()
    assert drafter.norm.weight.grad is not None and drafter.fc.weight.grad is not None


def test_data_parallel_scores_after_the_gather(tmp_path):
    """nn.DataParallel scatters forward kwargs along dim 0 (the lm_head too) and cannot gather Python stats."""
    target = _target()
    drafter = _drafter(target).train()
    seen = []
    hook = drafter.register_forward_pre_hook(lambda m, a, k: seen.append("loss_kwargs" in k), with_kwargs = True)
    args = Eagle3TrainingArguments(output_dir = str(tmp_path), report_to = "none", use_cpu = True, save_strategy = "no")
    ids = torch.randint(0, VOCAB, (2, 16))
    trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args,
                                   train_dataset = Dataset.from_list([{"input_ids": ids[0].tolist()}]))
    loss = trainer.compute_loss(torch.nn.DataParallel(drafter, device_ids = [0]), {"input_ids": ids, "labels": ids, "attention_mask": torch.ones_like(ids)})
    hook.remove()
    assert seen == [False] and torch.isfinite(loss)


def test_accumulated_batches_weight_every_token_equally(tmp_path):
    """With num_items_in_batch the loss is a sum over the microbatch divided by the logical-batch count."""
    target = _target()
    drafter = _drafter(target)
    args = Eagle3TrainingArguments(output_dir = str(tmp_path), report_to = "none", use_cpu = True, save_strategy = "no")
    ids = torch.randint(0, VOCAB, (1, 16))
    labels = ids.clone()
    labels[:, :10] = -100
    trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args,
                                   train_dataset = Dataset.from_list([{"input_ids": ids[0].tolist()}]))
    batch = {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)}
    one = trainer.compute_loss(drafter, dict(batch), num_items_in_batch = 1)
    seven = trainer.compute_loss(drafter, dict(batch), num_items_in_batch = 7)
    assert trainer.model_accepts_loss_kwargs
    assert torch.allclose(seven * 7, one)


def test_items_in_batch_count_the_supervised_rows(tmp_path):
    """Row t is supervised by labels[t + 1]: position 0 and padding never count, on any transformers."""
    target = _target()
    drafter = _drafter(target)
    args = Eagle3TrainingArguments(output_dir = str(tmp_path), report_to = "none", use_cpu = True, save_strategy = "no")
    trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args,
                                   train_dataset = Dataset.from_list([{"input_ids": [1, 2, 3]}]))
    batch = trainer.data_collator([{"input_ids": [5] * 6}, {"input_ids": [5] * 4}])
    assert int((batch["labels"] != -100).sum()) == 5 + 3
    loss_mask = (batch["labels"][:, 1:] != -100) & batch["attention_mask"][:, 1:].bool()
    assert torch.equal(batch["labels"][:, 1:] != -100, loss_mask)  # the loss sees the same rows


def test_draft_config_keeps_rope_on_every_transformers():
    """transformers < 5 LlamaConfig reads rope_theta / rope_scaling; >= 5 reads rope_parameters."""
    from transformers import LlamaConfig

    from unsloth_zoo.speculative.eagle3 import _draft_layer_config

    scaling = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
               "original_max_position_embeddings": 8192}
    text = LlamaConfig(hidden_size = 64, intermediate_size = 128, num_attention_heads = 4, num_key_value_heads = 2,
                       vocab_size = VOCAB, rope_theta = 500000.0, rope_scaling = dict(scaling))
    config = _draft_layer_config(text)
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    text.head_dim = config.head_dim
    assert torch.equal(LlamaRotaryEmbedding(config).inv_freq, LlamaRotaryEmbedding(text).inv_freq)


def test_draft_layer_updates_its_cache():
    """transformers < 4.56 attention takes `past_key_value`; a wrong name leaves the cache empty."""
    from transformers import DynamicCache

    target = _target()
    drafter = _drafter(target)
    layer = drafter.layers[0]
    H = drafter.config.hidden_size if hasattr(drafter, "config") else layer.hidden_norm.weight.shape[0]
    x = torch.randn(1, 4, H)
    positions = torch.arange(4)[None]
    cache = DynamicCache()
    layer(x, x, None, drafter.rotary_emb(x, positions), cache)
    assert cache.get_seq_length() == 4


def test_gemma4_per_layer_head_dim_does_not_break_the_draft_config():
    gemma4 = pytest.importorskip("transformers.models.gemma4.configuration_gemma4")
    from unsloth_zoo.speculative.eagle3 import _draft_layer_config

    text = gemma4.Gemma4TextConfig(vocab_size = VOCAB, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 4,
                                   num_attention_heads = 4, num_key_value_heads = 2)
    config = _draft_layer_config(text)
    assert config.num_attention_heads * config.head_dim == config.hidden_size or config.head_dim > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU to put layers on two devices")
def test_aux_states_from_layers_on_different_devices():
    from unsloth_zoo.speculative.eagle3 import aux_hidden_states

    captured = {0: torch.ones(1, 2, 4), 1: torch.ones(1, 2, 4, device = "cuda"), 2: torch.ones(1, 2, 4)}
    out = aux_hidden_states(captured, [1, 2, 3], device = torch.device("cuda"))
    assert out.device.type == "cuda" and out.shape == (1, 2, 12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU to put the embedding on another device")
def test_embedding_on_another_device_lands_on_the_drafter():
    target = _target()
    drafter = _drafter(target).cuda()
    drafter.set_embeddings(target.model.embed_tokens.weight)
    out = drafter.embed(torch.tensor([[1, 2, 3]]))
    assert out.device == drafter.fc.weight.device
    assert torch.equal(out.cpu(), target.model.embed_tokens.weight[[1, 2, 3]][None].to(out.dtype))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason = "needs a CUDA GPU for the fused soft KL kernel"
)
def test_fused_soft_kl_matches_the_torch_loss_and_gradients(monkeypatch):
    import copy
    from unsloth_zoo.speculative import soft_ce
    if soft_ce.triton is None or soft_ce._rocm():
        pytest.skip("needs Triton on a CUDA build for the fused soft KL kernel")
    from unsloth_zoo.speculative.capture import resolve_text_parts
    target = _target()
    base = _drafter(target).train()
    target = target.cuda()
    base = base.cuda()
    base.set_embeddings(target.model.embed_tokens.weight)
    lm = resolve_text_parts(target)["lm_head"].weight
    ids = torch.randint(0, VOCAB, (2, 24), device = "cuda")
    mask = torch.ones_like(ids)
    mask[1, 18:] = 0
    results = []
    orig = soft_ce._SoftKLSum.apply
    for flag in ("0", "1"):
        monkeypatch.setenv("UNSLOTH_FUSED_SOFT_KL", flag)
        calls = []
        monkeypatch.setattr(soft_ce._SoftKLSum, "apply", lambda *a: calls.append(1) or orig(*a))
        drafter = copy.deepcopy(base)
        aux, cap = _aux(target, drafter, ids, mask)
        hidden = drafter.forward_train(aux, ids, mask, 3, return_hidden = True)
        loss, stats = eagle3_chunked_loss(drafter, hidden, cap["final"][:, 1:], lm, mask[:, 1:].bool(), chunk_rows = 7)
        loss.backward()
        grads = {n: p.grad.clone() for n, p in drafter.named_parameters() if p.grad is not None}
        results.append((loss.detach(), stats, grads, len(calls)))
    (l0, s0, g0, c0), (l1, s1, g1, c1) = results
    assert c0 == 0 and c1 > 0
    assert torch.allclose(l0, l1, rtol = 1e-5, atol = 1e-6)
    assert s0["count"] == s1["count"] and s0["acc"] == s1["acc"]
    assert g0.keys() == g1.keys() and g0
    for name in g0:
        assert torch.allclose(g0[name], g1[name], rtol = 1e-4, atol = 1e-6), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU to keep the target lm_head on another device")
def test_chunked_loss_with_the_target_lm_head_on_another_device():
    target = _target()
    from unsloth_zoo.speculative.capture import resolve_text_parts
    lm = resolve_text_parts(target)["lm_head"].weight
    ids = torch.randint(0, VOCAB, (1, 12))
    mask = torch.ones_like(ids)
    drafter = _drafter(target).train()
    aux, cap = _aux(target, drafter, ids, mask)
    ref, _ = eagle3_chunked_loss(drafter, drafter.forward_train(aux, ids, mask, 2, return_hidden = True),
                                 cap["final"][:, 1:], lm, mask[:, 1:].bool())
    drafter = drafter.cuda()
    drafter.set_embeddings(target.model.embed_tokens.weight)
    hidden = drafter.forward_train(aux.cuda(), ids.cuda(), mask.cuda(), 2, return_hidden = True)
    loss, _ = eagle3_chunked_loss(drafter, hidden, cap["final"][:, 1:].cuda(), lm, mask[:, 1:].bool().cuda())
    assert torch.allclose(loss.cpu(), ref, atol = 1e-4)


def test_eagle3_compute_loss_applies_the_distributed_scale():
    import inspect
    assert "token_average_scale(self, num_items_in_batch)" in inspect.getsource(UnslothEagle3Trainer.compute_loss)


def test_aux_id_equal_to_the_layer_count_is_refused():
    """llama.cpp reads id == n_layer from the nextn output, which plain Llama / Qwen3 graphs never fill."""
    assert _aux_capture_ids([1, 2], 4) == [0, 1]
    with pytest.raises(ValueError, match = "aux layer id 4"):
        _aux_capture_ids([1, 4], 4)


def test_teacher_matches_softcapped_target_logits(tmp_path):
    """Gemma 4 softcaps its final logits: the trainer's teacher must be the distribution the target samples."""
    try:
        from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    except ImportError:
        pytest.skip("transformers has no Gemma 4")
    torch.manual_seed(0)
    cfg = Gemma4TextConfig(vocab_size = VOCAB, hidden_size = 64, intermediate_size = 128, num_hidden_layers = LAYERS,
                           num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, global_head_dim = 16,
                           max_position_embeddings = 256, final_logit_softcapping = 30.0, hidden_size_per_layer_input = 0,
                           vocab_size_per_layer_input = VOCAB, layer_types = ["sliding_attention", "full_attention"] * (LAYERS // 2),
                           sliding_window = 64, num_kv_shared_layers = 0, enable_moe_block = False)
    cfg._attn_implementation = "eager"
    target = Gemma4ForCausalLM(cfg).eval()
    with torch.no_grad():
        target.lm_head.weight.mul_(40.0)  # raw logits well past the cap
    gen = torch.Generator().manual_seed(1)
    d2t, t2d = build_eagle3_vocab_map([torch.randint(0, VOCAB, (2000,), generator = gen).tolist()], VOCAB, DRAFT_VOCAB)
    drafter = build_eagle3_drafter(target, d2t, t2d).eval()

    class Tok:
        pad_token_id = 0
        eos_token_id = 0

    args = Eagle3TrainingArguments(output_dir = str(tmp_path / "out"), report_to = "none", use_cpu = True)
    trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args, processing_class = Tok(),
                                   train_dataset = Dataset.from_list([{"input_ids": [1, 2]}]))
    ids = torch.randint(0, VOCAB, (2, 20), generator = gen)
    labels = ids.clone()
    labels[:, :5] = -100
    with torch.no_grad():
        loss = trainer.compute_loss(drafter, {"input_ids": ids, "labels": labels})
        teacher = target(ids).logits[:, 1:, t2d]
        assert float(teacher.abs().max()) < 30.0 < float(target.lm_head(target.model(ids).last_hidden_state).abs().max())
        cap = run_frozen_target(target, ids, layer_ids = _aux_capture_ids(drafter.aux_layer_ids, LAYERS))
        steps = drafter.forward_train(aux_hidden_states(cap, drafter.aux_layer_ids), ids, None, 3)
        ref, _ = eagle3_loss(steps, teacher, labels[:, 1:] != -100)
    assert torch.allclose(loss, ref, rtol = 1e-4, atol = 1e-5), (float(loss), float(ref))


def test_accumulation_window_count_reaches_the_loss(tmp_path, monkeypatch):
    """GA=2 x bs=1 must step like bs=2: unsloth's batch counter sums the window, even though its
    Trainer.__init__ wrapper clears the count marker on the model before init."""
    import copy
    from transformers import Trainer
    from unsloth_zoo.loss_utils import NUM_ITEMS_LABELS_ATTR, _unsloth_get_batch_samples

    init = Trainer.__init__

    def unsloth_init(self, *args, model = None, **kwargs):
        model.__dict__.pop(NUM_ITEMS_LABELS_ATTR, None)
        init(self, *args, model = model, **kwargs)

    monkeypatch.setattr(Trainer, "__init__", unsloth_init)
    monkeypatch.setattr(Trainer, "get_batch_samples", _unsloth_get_batch_samples)
    target = _target()
    drafter = _drafter(target)
    gen = torch.Generator().manual_seed(2)
    ids = [torch.randint(0, VOCAB, (24,), generator = gen).tolist() for _ in range(2)]
    rows = [{"input_ids": ids[0], "labels": [-100] * 20 + ids[0][20:]},
            {"input_ids": ids[1], "labels": [-100] * 2 + ids[1][2:]}]

    def step(bs, ga):
        d = copy.deepcopy(drafter).train()
        seen = []

        class T(UnslothEagle3Trainer):
            def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None):
                seen.append(num_items_in_batch if num_items_in_batch is None else int(num_items_in_batch))
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

        args = Eagle3TrainingArguments(output_dir = str(tmp_path / f"{bs}_{ga}"), per_device_train_batch_size = bs,
                                       gradient_accumulation_steps = ga, max_steps = 1, learning_rate = 1e-2,
                                       optim = "sgd", max_grad_norm = 0, report_to = "none", save_strategy = "no",
                                       use_cpu = True)
        T(model = d, target_model = target, args = args, train_dataset = Dataset.from_list(rows)).train()
        return seen, d.fc.weight.detach() - drafter.fc.weight.detach()

    torch.manual_seed(0)
    seen_full, full = step(2, 1)
    torch.manual_seed(0)
    seen_ga, ga = step(1, 2)
    assert seen_full == [26] and seen_ga == [26, 26]
    assert torch.allclose(ga, full, rtol = 1e-4, atol = 1e-7)


def test_data_parallel_loss_is_the_gathered_token_mean(tmp_path):
    """Under DataParallel the count arrives once per GPU and the loss is scored once over the gathered
    batch, so it must equal the single-device loss (Trainer's loss.mean() then leaves it alone)."""
    target = _target()
    drafter = _drafter(target)
    args = Eagle3TrainingArguments(output_dir = str(tmp_path), report_to = "none", use_cpu = True, save_strategy = "no")
    ids = torch.randint(0, VOCAB, (2, 16))
    trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args,
                                   train_dataset = Dataset.from_list([{"input_ids": ids[0].tolist()}]))
    batch = {"input_ids": ids, "labels": ids, "attention_mask": torch.ones_like(ids)}
    single = trainer.compute_loss(drafter, dict(batch), num_items_in_batch = torch.tensor(30))
    args._n_gpu = 2
    dp = trainer.compute_loss(torch.nn.DataParallel(drafter, device_ids = [0]), dict(batch), num_items_in_batch = torch.tensor([30, 30]))
    assert dp.dim() == 0 and torch.allclose(dp, single)


def _reference_ttt_masks(valid, T, steps, dtype):
    idx = torch.arange(T)
    allowed = (idx[None, :, None] >= idx[None, None, :]) & valid[:, :, None] & valid[:, None, :]
    diag = (idx[:, None] == idx[None, :]).unsqueeze(0).expand(valid.shape[0], -1, -1)
    allowed = allowed | diag
    out = []
    for k in range(steps):
        if k:
            allowed = torch.cat([allowed, diag], dim = -1)
        out.append(torch.zeros(allowed.shape, dtype = dtype).masked_fill(~allowed, torch.finfo(dtype).min)[:, None])
    return out


def _record_draft_masks(drafter, monkeypatch):
    seen = []
    layer = drafter.layers[0]
    original = layer.forward

    def spy(embeds, hidden, attention_mask, position_embeddings, past_key_values):
        seen.append(attention_mask)
        return original(embeds, hidden, attention_mask, position_embeddings, past_key_values)

    monkeypatch.setattr(layer, "forward", spy)
    return seen


@pytest.mark.parametrize("T,steps", [(15, 3), (16, 1), (21, 5)])
def test_ttt_masks_equal_the_reference_and_share_one_buffer(monkeypatch, T, steps):
    target = _target()
    drafter = _drafter(target)
    gen = torch.Generator().manual_seed(T)
    ids = torch.randint(0, VOCAB, (3, T + 1), generator = gen)
    lengths = [T + 1, T - 4, 1]
    mask = torch.zeros(3, T + 1, dtype = torch.long)
    for b, n in enumerate(lengths):
        mask[b, :n] = 1
    aux, _ = _aux(target, drafter, ids, mask)
    seen = _record_draft_masks(drafter, monkeypatch)
    with torch.no_grad():
        drafter.forward_train(aux, ids, mask, steps)
    ref = _reference_ttt_masks(mask[:, 1:].bool(), T, steps, torch.float32)
    assert len(seen) == steps
    for got, want in zip(seen, ref):
        assert got.dtype == want.dtype and torch.equal(got, want)
        assert got.untyped_storage().data_ptr() == seen[0].untyped_storage().data_ptr()
        assert got.stride(-2) % 8 == 0
    seen.clear()
    with torch.no_grad():
        drafter.forward_train(aux, ids, None, steps)
    ref = _reference_ttt_masks(torch.ones(3, T, dtype = torch.bool), T, steps, torch.float32)
    for got, want in zip(seen, ref):
        assert got.shape[0] == 1 and torch.equal(got.expand_as(want), want)


def test_sdpa_ttt_mask_is_built_in_the_autocast_dtype(monkeypatch):
    target = _target()
    drafter = _drafter(target)
    assert drafter.config._attn_implementation == "sdpa"
    ids = torch.randint(0, VOCAB, (2, 13))
    aux, _ = _aux(target, drafter, ids)
    seen = _record_draft_masks(drafter, monkeypatch)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16):
        drafter.forward_train(aux, ids, None, 3)
    ref = _reference_ttt_masks(torch.ones(2, 12, dtype = torch.bool), 12, 3, torch.float32)
    for got, want in zip(seen, ref):
        assert got.dtype == torch.bfloat16 and torch.equal(got.expand_as(want), want.to(torch.bfloat16))


def test_trainer_without_padding_matches_the_padded_mask_path(tmp_path):
    target = _target()
    drafter = _drafter(target)
    ids = torch.randint(0, VOCAB, (2, 17))
    labels = ids.clone()
    labels[:, :5] = -100
    aux, cap = _aux(target, drafter, ids)
    loss_mask = labels[:, 1:] != -100
    kwargs = dict(final_hidden = cap["final"][:, 1:], lm_head_weight = target.lm_head.weight, loss_mask = loss_mask)
    full = drafter(aux, ids, torch.ones_like(ids), 3, loss_kwargs = kwargs)[0]
    none = drafter(aux, ids, None, 3, loss_kwargs = kwargs)[0]
    assert torch.equal(full, none)


@pytest.mark.parametrize("amp", [False, True])
def test_right_padding_shares_bias_and_preserves_gradients(tmp_path, monkeypatch, amp):
    target = _target()
    drafter = _drafter(target).train()
    args = Eagle3TrainingArguments(output_dir = str(tmp_path), report_to = "none", use_cpu = True)
    ids = torch.randint(0, VOCAB, (4, 17))
    trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args,
                                   train_dataset = Dataset.from_list([{"input_ids": ids[0].tolist()}]))
    mask = torch.arange(17)[None, :] < torch.tensor([17, 11, 2, 1])[:, None]
    labels = ids.clone()  # padding intentionally not marked -100
    labels[0, :5] = -100
    keep = mask[:, 1:] & (labels[:, 1:] != -100)
    seen = _record_draft_masks(drafter, monkeypatch)
    params = [p for p in drafter.parameters() if p.requires_grad]
    with torch.autocast("cpu", dtype = torch.bfloat16, enabled = amp):
        aux, cap = _aux(target, drafter, ids, mask)
        kwargs = dict(final_hidden = cap["final"][:, 1:], lm_head_weight = target.lm_head.weight, loss_mask = keep)
        ref, stats = drafter(aux, ids, mask, 3, loss_kwargs = kwargs)
    expected = torch.autograd.grad(ref, params)
    full_bytes = seen[0].untyped_storage().nbytes()
    seen.clear()
    with torch.autocast("cpu", dtype = torch.bfloat16, enabled = amp):
        loss = trainer.compute_loss(drafter, dict(input_ids = ids, labels = labels, attention_mask = mask))
    assert seen[0].untyped_storage().nbytes() * len(ids) == full_bytes
    assert trainer._eagle3_log[-1] == stats
    assert torch.equal(loss, ref)
    for got, want in zip(torch.autograd.grad(loss, params), expected):
        assert torch.equal(got, want)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_unscored_padding_does_not_enter_the_loss(dtype):
    target = _target()
    drafter = _drafter(target).to(dtype)
    # The padded rows sum to more than fp16 can represent. Step 1 has no supervised rows.
    hidden = [torch.full((2, 16, 64), 64.0, dtype = dtype, requires_grad = True) for _ in range(2)]
    mask = torch.zeros(2, 16, dtype = torch.bool)
    mask[0, 0] = True
    loss, stats = eagle3_chunked_loss(drafter, hidden, torch.zeros_like(hidden[0]), target.lm_head.weight,
                                      mask, normalizer = 1)
    assert stats["count"] == [1, 0] and torch.isfinite(loss)
    assert loss.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    loss.backward()
    assert torch.isfinite(hidden[0].grad).all() and not hidden[0].grad[~mask].any()
    assert not hidden[1].grad.any()


def test_compute_loss_shares_draft_mask_only_for_valid_prefixes(tmp_path, monkeypatch):
    import unsloth_zoo.speculative.eagle3 as eagle3
    target = _target()
    drafter = _drafter(target)
    args = Eagle3TrainingArguments(output_dir = str(tmp_path), report_to = "none", use_cpu = True, save_strategy = "no")
    ids = torch.randint(0, VOCAB, (2, 16))
    trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args,
                                   train_dataset = Dataset.from_list([{"input_ids": ids[0].tolist()}]))
    seen = {"draft": [], "target": []}
    run_target, draft_forward = eagle3.run_frozen_target, type(drafter).forward

    def spy_target(model, input_ids, attention_mask = None, **kw):
        seen["target"].append(attention_mask)
        return run_target(model, input_ids, attention_mask = attention_mask, **kw)

    def spy_draft(self, aux, input_ids, attention_mask = None, *a, **kw):
        seen["draft"].append(attention_mask)
        return draft_forward(self, aux, input_ids, attention_mask, *a, **kw)

    monkeypatch.setattr(eagle3, "run_frozen_target", spy_target)
    monkeypatch.setattr(type(drafter), "forward", spy_draft)
    ones = torch.ones_like(ids)
    padded = ones.clone()
    padded[1, 11:] = 0
    holes = padded.clone()
    holes[1, 5] = 0
    labels = ids.masked_fill(padded == 0, -100)
    # On a single GPU, constructing DataParallel already moves the drafter.
    # Run the CPU call first, then keep the full batch on one replica for the mask spy.
    for parallel in (False, True):
        model = torch.nn.DataParallel(drafter, device_ids = [0]) if parallel else drafter
        n = torch.tensor([30, 30]) if parallel else torch.tensor(30)
        args._n_gpu = 2 if parallel else 1
        for mask in (ones, padded, holes):
            seen["draft"].clear()
            seen["target"].clear()
            trainer.compute_loss(model, {"input_ids": ids, "labels": labels, "attention_mask": mask}, num_items_in_batch = n)
            assert seen["target"][0] is mask
            if mask is holes:
                assert torch.equal(seen["draft"][0].cpu(), holes)
            else:
                assert seen["draft"] == [None]
    with pytest.raises(ValueError, match = "right-padded"):
        trainer.compute_loss(drafter, {"input_ids": ids, "labels": ids, "attention_mask": padded.flip(-1)})


@pytest.mark.parametrize("mask_dtype", [torch.float32, torch.bfloat16])
def test_ttt_bias_traces_without_a_graph_break(mask_dtype):
    from unsloth_zoo.speculative.eagle3 import _ttt_bias
    torch._dynamo.reset()
    valid = torch.ones(2, 15, dtype = torch.bool)
    valid[1, 10:] = False
    with torch._dynamo.config.patch(capture_scalar_outputs = False):
        explained = torch._dynamo.explain(_ttt_bias)(valid, 15, 3, torch.float32, mask_dtype, "cpu")
    assert explained.graph_break_count == 0, explained.break_reasons


def test_bf16_drafter_keeps_fp32_rope_frequencies(tmp_path):
    target = _target()
    reference = _drafter(target)
    expected = reference.rotary_emb.inv_freq.clone()
    assert expected.dtype == torch.float32
    built = build_eagle3_drafter(target, reference.d2t, reference.t2d, dtype = torch.bfloat16)
    save_eagle3_drafter(str(tmp_path), built, "verifier")
    loaded = load_eagle3_drafter(str(tmp_path), target, dtype = torch.bfloat16)
    for drafter in (built, loaded, reference.half()):
        assert drafter.fc.weight.dtype in (torch.bfloat16, torch.float16)
        assert drafter.rotary_emb.inv_freq.dtype == torch.float32
        assert torch.equal(drafter.rotary_emb.inv_freq, expected)


@pytest.mark.parametrize("S,steps", [(2, 3), (3, 5), (4, 7)])
def test_samples_shorter_than_ttt_steps_train(S, steps):
    target = _target()
    drafter = _drafter(target).train()
    ids = torch.randint(1, VOCAB, (2, S), generator = torch.Generator().manual_seed(S))
    aux, cap = _aux(target, drafter, ids)
    mask = torch.ones(2, S - 1, dtype = torch.bool)
    hidden = drafter(aux, ids, None, steps, return_hidden = True)
    assert [h.shape[1] for h in hidden] == [S - 1] * steps
    loss, stats = eagle3_chunked_loss(drafter, hidden, cap["final"][:, 1:], target.lm_head.weight, mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert stats["count"] == [float(2 * max(S - 1 - k, 0)) for k in range(steps)]
    logits = drafter(aux, ids, None, steps)
    teacher = drafter.target_logits(cap["final"][:, 1:], target.lm_head.weight)
    dense, dense_stats = eagle3_loss(logits, teacher, mask)
    assert torch.isfinite(dense) and dense_stats["count"] == stats["count"]


@pytest.mark.parametrize("draft_vocab", [DRAFT_VOCAB, VOCAB], ids = ["draft_vocab", "full_vocab"])
def test_resume_from_checkpoint_continues_the_run(tmp_path, draft_vocab):
    """A full-vocab drafter saves no d2t / t2d; Trainer's own checkpoint load then crashed on the nn.Module drafter."""
    target = _target()
    gen = torch.Generator().manual_seed(1)
    d2t, t2d = build_eagle3_vocab_map([torch.randint(0, VOCAB, (2000,), generator = gen).tolist()], VOCAB, draft_vocab)
    rows = [{"input_ids": torch.randint(0, VOCAB, (24,), generator = gen).tolist()} for _ in range(8)]
    for r in rows:
        r["labels"] = [-100] * 6 + r["input_ids"][6:]

    class Tok:
        pad_token_id = 0
        eos_token_id = 0

    def run(resume = None):
        drafter = build_eagle3_drafter(target, d2t, t2d).train()
        args = Eagle3TrainingArguments(output_dir = str(tmp_path / "out"), per_device_train_batch_size = 4, max_steps = 2,
                                       learning_rate = 1e-2, report_to = "none", save_strategy = "steps", save_steps = 1,
                                       logging_steps = 1, use_cpu = True, seed = 0)
        trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args,
                                       train_dataset = Dataset.from_list(rows), processing_class = Tok())
        trainer.train(resume_from_checkpoint = resume)
        return drafter

    full = run()
    resumed = run(str(tmp_path / "out" / "checkpoint-1"))
    assert not resumed.lm_head.weight.requires_grad
    for key, value in full.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[key], value, msg = key)


def test_load_best_model_at_end_restores_the_best_checkpoint(tmp_path):
    target = _target()
    gen = torch.Generator().manual_seed(1)
    d2t, t2d = build_eagle3_vocab_map([torch.randint(0, VOCAB, (2000,), generator = gen).tolist()], VOCAB, VOCAB)
    rows = [{"input_ids": torch.randint(0, VOCAB, (24,), generator = gen).tolist()} for _ in range(8)]
    for r in rows:
        r["labels"] = [-100] * 6 + r["input_ids"][6:]

    class Tok:
        pad_token_id = 0
        eos_token_id = 0

    drafter = build_eagle3_drafter(target, d2t, t2d).train()
    args = Eagle3TrainingArguments(output_dir = str(tmp_path), per_device_train_batch_size = 4, max_steps = 3,
                                   learning_rate = 1e-2, report_to = "none", save_strategy = "steps", save_steps = 1,
                                   eval_strategy = "steps", eval_steps = 1, load_best_model_at_end = True,
                                   metric_for_best_model = "loss", greater_is_better = False, use_cpu = True, seed = 0)
    trainer = UnslothEagle3Trainer(model = drafter, target_model = target, args = args, train_dataset = Dataset.from_list(rows),
                                   eval_dataset = Dataset.from_list(rows[:4]), processing_class = Tok())
    trainer.train()
    best = load_eagle3_drafter(trainer.state.best_model_checkpoint, target)
    assert not drafter.lm_head.weight.requires_grad
    for key, value in best.state_dict().items():
        torch.testing.assert_close(drafter.state_dict()[key], value.to(drafter.state_dict()[key].dtype), msg = key)
