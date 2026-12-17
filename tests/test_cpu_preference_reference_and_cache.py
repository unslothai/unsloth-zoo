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

import dataclasses
import inspect

import pytest
import torch

V = 256


def _fixture(path, rope_theta = None, tokens = V, tie = False):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size = V, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 256,
        bos_token_id = 1, eos_token_id = 2, pad_token_id = 0, tie_word_embeddings = tie,
    )
    if rope_theta is not None:
        if isinstance(getattr(config, "rope_parameters", None), dict):
            config.rope_parameters["rope_theta"] = rope_theta
        else:
            config.rope_theta = rope_theta
    Qwen3ForCausalLM(config).save_pretrained(path)
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{str(i): i for i in range(4, tokens)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>", unk_token = "<unk>",
    ).save_pretrained(path)
    return str(path)


def _load(path, **kwargs):
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults

    install_cpu_training_defaults()
    kwargs.setdefault("full_finetuning", True)
    return loader.FastCPUModel.from_pretrained(path, dtype = torch.float32, load_in_4bit = False,
                                              use_gradient_checkpointing = False, **kwargs)


def _words(g, n):
    return " ".join(str(int(i)) for i in torch.randint(4, V, (n,), generator = g))


def _rows(kind):
    g = torch.Generator().manual_seed(1)
    if kind == "KTO":
        return [{"prompt": _words(g, 6 + i) + " ", "completion": _words(g, 5 + i), "label": i % 2 == 0}
                for i in range(4)]
    return [{"prompt": _words(g, 6 + i) + " ", "chosen": _words(g, 5 + 2 * i), "rejected": _words(g, 4)}
            for i in range(4)]


def _config(kind, tmp_path, **extra):
    import trl

    config_cls = getattr(trl, f"{kind}Config")
    values = dict(output_dir = str(tmp_path / "out"), per_device_train_batch_size = 4, report_to = "none",
                  beta = 0.1, remove_unused_columns = False, use_cpu = True, bf16 = False, fp16 = False,
                  max_steps = 1, dataset_num_proc = None, disable_tqdm = True, logging_steps = 1)
    values.update(extra)
    fields = {f.name for f in dataclasses.fields(config_cls)}
    return config_cls(**{k: v for k, v in values.items() if k in fields})


def _reloads_reference(trainer_cls, name = "create_model_from_path"):
    return any(
        name in inspect.unwrap(vars(c)["__init__"]).__code__.co_names
        for c in trainer_cls.__mro__ if c.__module__.startswith("trl.") and "__init__" in vars(c)
    )


@pytest.mark.parametrize("kind", ["DPO", "KTO", "KTO-experimental"])
def test_implicit_reference_is_the_trained_policy(tmp_path, kind):
    import trl
    from datasets import Dataset

    if kind == "KTO-experimental":
        kind = "KTO"
        try:
            import importlib
            trainer_cls = importlib.import_module("trl.experimental.kto").KTOTrainer
        except (ImportError, AttributeError):
            pytest.skip("this TRL has no trl.experimental.kto")
    else:
        trainer_cls = getattr(trl, f"{kind}Trainer")
    if not _reloads_reference(trainer_cls):
        pytest.skip(f"this TRL's {kind}Trainer copies the policy for its reference")
    path = _fixture(tmp_path / "tiny")
    model, tokenizer = _load(path)
    original = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        g = torch.Generator().manual_seed(2)
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator = g, dtype = p.dtype) * 0.01)
    policy = {k: v.detach().clone() for k, v in model.state_dict().items()}

    dataset = Dataset.from_list(_rows(kind))
    trainer = trainer_cls(model = model, ref_model = None, args = _config(kind, tmp_path),
                          train_dataset = dataset, processing_class = tokenizer)
    reference = trainer.ref_model.state_dict()
    assert reference.keys() == policy.keys()
    stale = [k for k, v in policy.items() if not torch.equal(reference[k], v)]
    assert not stale, (
        f"{len(stale)} of {len(policy)} reference tensors are not the in-memory policy ({trainer_cls.__module__}); "
        f"first {stale[0]}: max gap to the policy {float((reference[stale[0]] - policy[stale[0]]).abs().max()):.4g}"
    )
    for key, value in policy.items():
        assert reference[key].data_ptr() != model.state_dict()[key].data_ptr(), key

    # An explicit reference is the caller's: the original checkpoint stays as it was.
    explicit = type(model).from_pretrained(path, dtype = torch.float32)
    trainer = trainer_cls(model = model, ref_model = explicit, args = _config(kind, tmp_path),
                          train_dataset = dataset, processing_class = tokenizer)
    for key, value in trainer.ref_model.state_dict().items():
        assert torch.equal(value, original[key]), key



@pytest.mark.parametrize("tie", [False, True])
def test_implicit_reference_takes_the_policy_dtype(tmp_path, tie):
    """model_init_kwargs dtype reloads TRL's reference in another dtype than the float32 policy: the SFT weights
    still reach it, cast to the policy dtype, with tied rows kept tied."""
    import trl
    from datasets import Dataset

    if not _reloads_reference(trl.DPOTrainer):
        pytest.skip("this TRL's DPOTrainer copies the policy for its reference")
    model, tokenizer = _load(_fixture(tmp_path / "tiny", tie = tie))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01)
    policy = {k: v.detach().clone() for k, v in model.state_dict().items()}
    config = _config("DPO", tmp_path, model_init_kwargs = {"dtype": "bfloat16"})
    trainer = trl.DPOTrainer(model = model, ref_model = None, args = config,
                             train_dataset = Dataset.from_list(_rows("DPO")), processing_class = tokenizer)
    reference = trainer.ref_model.state_dict()
    stale = [k for k, v in policy.items() if reference[k].dtype != v.dtype or not torch.equal(reference[k], v)]
    assert not stale, stale[:3]
    if tie:
        ref = trainer.ref_model
        assert ref.get_input_embeddings().weight is ref.get_output_embeddings().weight

def _reward(completions, **kwargs):
    return [float(len(c)) for c in completions]


def _rl_config(kind, tmp_path, **extra):
    import trl

    config_cls = getattr(trl, f"{kind}Config")
    values = dict(output_dir = str(tmp_path / "out"), per_device_train_batch_size = 4, num_generations = 2,
                  max_completion_length = 4, beta = 0.1, report_to = "none", use_cpu = True, bf16 = False,
                  fp16 = False, max_steps = 1, use_vllm = False, disable_tqdm = True, logging_steps = 1)
    values.update(extra)
    fields = {f.name for f in dataclasses.fields(config_cls)}
    return config_cls(**{k: v for k, v in values.items() if k in fields})


@pytest.mark.parametrize("positional", [False, True], ids = ["keyword", "positional"])
@pytest.mark.parametrize("kind", ["GRPO", "RLOO"])
def test_rl_implicit_reference_is_the_trained_policy(tmp_path, kind, positional):
    import trl
    from datasets import Dataset

    trainer_cls = getattr(trl, f"{kind}Trainer")
    if "reward_funcs" not in inspect.signature(trainer_cls.__init__).parameters:
        pytest.skip(f"this TRL's {kind}Trainer predates reward_funcs")
    path = _fixture(tmp_path / "tiny")
    model, tokenizer = _load(path)
    with torch.no_grad():
        g = torch.Generator().manual_seed(2)
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator = g, dtype = p.dtype) * 0.01)
    policy = {k: v.detach().clone() for k, v in model.state_dict().items()}
    dataset = Dataset.from_list([{"prompt": _words(torch.Generator().manual_seed(i), 5)} for i in range(8)])

    def build(**extra):
        kwargs = dict(args = _rl_config(kind, tmp_path, **extra), train_dataset = dataset, processing_class = tokenizer)
        if positional:
            return trainer_cls(model, [_reward], **kwargs)
        return trainer_cls(model = model, reward_funcs = [_reward], **kwargs)

    reference = build().ref_model.state_dict()
    assert reference.keys() == policy.keys()
    for key, value in policy.items():
        assert torch.equal(reference[key], value), key
        assert reference[key].data_ptr() != model.state_dict()[key].data_ptr(), key
    assert build(beta = 0.0).ref_model is None


def test_precomputed_reference_cache_keys_on_ld_alpha(tmp_path):
    import trl
    from datasets import Dataset

    if "ld_alpha" not in {f.name for f in dataclasses.fields(trl.DPOConfig)}:
        pytest.skip("this TRL has no ld_alpha")
    precompute = getattr(trl.DPOTrainer, "_precompute_ref_logps", None)
    if precompute is None or "_precompute_model_hash" not in precompute.__code__.co_names:
        pytest.skip("this TRL does not cache precomputed reference scores across trainers")
    path = _fixture(tmp_path / "tiny")
    model, tokenizer = _load(path)
    rows = _rows("DPO")
    Dataset.from_list(rows).save_to_disk(str(tmp_path / "shared"))
    Dataset.from_list(rows).save_to_disk(str(tmp_path / "fresh"))

    def scores(folder, ld_alpha):
        dataset = Dataset.load_from_disk(str(tmp_path / folder))
        fingerprint = dataset._fingerprint
        trainer = trl.DPOTrainer(
            model = model, ref_model = None, train_dataset = dataset, processing_class = tokenizer,
            args = _config("DPO", tmp_path, precompute_ref_log_probs = True, max_length = None, ld_alpha = ld_alpha),
        )
        assert dataset._fingerprint == fingerprint
        data = trainer.train_dataset
        return torch.tensor([data["ref_chosen_logps"], data["ref_rejected_logps"]])

    standard = scores("shared", None)
    weighted = scores("shared", 0.25)
    oracle = scores("fresh", 0.25)
    assert not torch.equal(standard, oracle)  # the tail weight changes these rows
    assert torch.equal(weighted, oracle)
    assert torch.equal(scores("shared", None), standard)  # standard DPO keeps its own entry


def _sft(model, tokenizer, tmp_path, words = "4 5 6 7 8 9 10 11"):
    """Two real SFT steps, as a user trains before preference / RL training."""
    import trl
    from datasets import Dataset

    g = torch.Generator().manual_seed(3)
    rows = [{"text": f"{words} {_words(g, 8)}"} for _ in range(4)]
    config = dict(output_dir = str(tmp_path / "sft"), per_device_train_batch_size = 2, max_steps = 2,
                  learning_rate = 5e-2, lr_scheduler_type = "constant", warmup_steps = 0, report_to = "none",
                  use_cpu = True, bf16 = False, fp16 = False, dataset_num_proc = None, disable_tqdm = True,
                  optim = "adamw_torch", packing = False, save_strategy = "no")
    fields = {f.name for f in dataclasses.fields(trl.SFTConfig)}
    trl.SFTTrainer(model = model, args = trl.SFTConfig(**{k: v for k, v in config.items() if k in fields}),
                   train_dataset = Dataset.from_list(rows), processing_class = tokenizer).train()


def _first_log(trainer):
    return next(entry for entry in trainer.state.log_history if "loss" in entry)


def _step_zero_checks(kind, trainer):
    """Policy == reference at step 0: DPO loss log(2), KTO loss 0.5 and KL 0, GRPO / RLOO KL 0."""
    import math

    trainer.train()
    log = _first_log(trainer)
    # TRL before 0.26 logs the loss rounded to 4 decimals.
    if kind == "DPO":
        assert abs(log["loss"] - math.log(2)) < 1e-4, log
        assert abs(log.get("rewards/margins", 0.0)) < 1e-6, log
    elif kind == "KTO":
        assert abs(log["loss"] - 0.5) < 1e-4, log
        assert abs(log.get("kl", 0.0)) < 1e-5, log
    else:
        assert abs(log["kl"]) < 1e-6, log


@pytest.mark.parametrize("adapter", ["token_rows", "embedding_lora"])
@pytest.mark.parametrize("kind", ["DPO", "KTO", "GRPO", "RLOO"])
def test_reference_adapter_keeps_sft_embedding_rows(tmp_path, kind, adapter):
    """TRL builds the reference adapter by copying ".default." parameters: PEFT's ParameterDict entries (embedding
    LoRA, trainable token rows) end in ".default" and were left at their init, so step 0 already had KL > 0."""
    import trl
    from datasets import Dataset
    from unsloth_zoo.cpu import loader

    trainer_cls = getattr(trl, f"{kind}Trainer")
    if not _reloads_reference(trainer_cls, "add_adapter"):
        pytest.skip(f"this TRL's {kind}Trainer uses the base model (adapters off) as its reference")
    path = _fixture(tmp_path / "tiny")
    model, tokenizer = _load(path, full_finetuning = False)
    extra = {"trainable_token_indices": [4, 5]} if adapter == "token_rows" else {}
    targets = ["q_proj", "v_proj"] + (["model.embed_tokens"] if adapter == "embedding_lora" else [])
    model = loader.FastCPUModel.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = targets,
                                               use_gradient_checkpointing = False, **extra)
    _sft(model, tokenizer, tmp_path)
    ids = torch.tensor([[1, 4, 5, 6, 7, 4, 5, 9]])
    with torch.no_grad():
        policy = model(input_ids = ids).logits.clone()

    if kind in ("DPO", "KTO"):
        rows = [{**row, "prompt": "4 5 " + row["prompt"]} for row in _rows(kind)]
        trainer = trainer_cls(model = model, args = _config(kind, tmp_path, learning_rate = 1e-3, max_length = None),
                              train_dataset = Dataset.from_list(rows), processing_class = tokenizer)
    else:
        dataset = Dataset.from_list([{"prompt": "4 5 " + _words(torch.Generator().manual_seed(i), 5)}
                                     for i in range(8)])
        trainer = trainer_cls(model = model, reward_funcs = [_reward], train_dataset = dataset,
                              processing_class = tokenizer, args = _rl_config(kind, tmp_path, beta = 0.3))
    assert "ref" in model.peft_config
    params = dict(model.named_parameters())
    copied = [n for n in params if n.endswith(".default")]
    assert copied, "fixture has no ParameterDict adapter weights"
    for name in copied:
        assert torch.equal(model.get_parameter(name[:-len("default")] + "ref"), params[name]), name
    model.set_adapter("ref")
    try:
        with torch.no_grad():
            torch.testing.assert_close(model(input_ids = ids).logits, policy, rtol = 0, atol = 1e-6)
    finally:
        model.set_adapter("default")
    _step_zero_checks(kind, trainer)


@pytest.mark.parametrize("kind", ["DPO", "KTO"])
def test_implicit_reference_after_vocab_resize(tmp_path, kind):
    """resize_model_vocab grows the policy; TRL reloads the original checkpoint, so the reference kept the old
    vocabulary: a new token id raised IndexError and old ids scored against pre-SFT weights."""
    import trl
    from datasets import Dataset

    trainer_cls = getattr(trl, f"{kind}Trainer")
    if not _reloads_reference(trainer_cls):
        pytest.skip(f"this TRL's {kind}Trainer copies the policy for its reference")
    path = _fixture(tmp_path / "tiny")
    model, tokenizer = _load(path, resize_model_vocab = V + 2)
    tokenizer.add_tokens(["new0", "new1"])
    assert tokenizer.convert_tokens_to_ids("new1") == V + 1
    _sft(model, tokenizer, tmp_path, words = "new0 new1 4 5")
    policy = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rows = [{**row, "prompt": "new0 new1 " + row["prompt"]} for row in _rows(kind)]
    trainer = trainer_cls(model = model, ref_model = None, train_dataset = Dataset.from_list(rows),
                          processing_class = tokenizer,
                          args = _config(kind, tmp_path, learning_rate = 1e-3, max_length = None))
    reference = trainer.ref_model.state_dict()
    for key, value in policy.items():
        assert torch.equal(reference[key], value), key
        assert reference[key].data_ptr() != model.state_dict()[key].data_ptr(), key
    _step_zero_checks(kind, trainer)


@pytest.mark.parametrize("subclass", [False, True], ids = ["stock", "subclass"])
def test_precomputed_reference_cache_keys_on_rope(tmp_path, subclass):
    """The cached reference scores were keyed on the weights only: the same weights with other RoPE settings
    (a GGUF's rope_freqs, rope_scaling at load) reused the first run's scores. A subclass defined elsewhere (as
    trl.experimental.kto's KTOTrainer is) keeps the key."""
    import trl
    from datasets import Dataset

    trainer_cls = type("UserDPOTrainer", (trl.DPOTrainer,), {}) if subclass else trl.DPOTrainer

    precompute = getattr(trl.DPOTrainer, "_precompute_ref_logps", None)
    if precompute is None or "_precompute_model_hash" not in precompute.__code__.co_names:
        pytest.skip("this TRL does not cache precomputed reference scores across trainers")
    rows = _rows("DPO")
    Dataset.from_list(rows).save_to_disk(str(tmp_path / "shared"))
    Dataset.from_list(rows).save_to_disk(str(tmp_path / "fresh"))

    tokenizers = []

    def scores(folder, theta):
        model, tokenizer = _load(_fixture(tmp_path / f"tiny_{theta}", rope_theta = theta))
        # One tokenizer object: a reloaded one hashes its path into the tokenized dataset's fingerprint.
        tokenizers.append(tokenizer)
        tokenizer = tokenizers[0]
        dataset = Dataset.load_from_disk(str(tmp_path / folder))
        trainer = trainer_cls(
            model = model, ref_model = None, train_dataset = dataset, processing_class = tokenizer,
            args = _config("DPO", tmp_path, precompute_ref_log_probs = True, max_length = None),
        )
        data = trainer.train_dataset
        return torch.tensor([data["ref_chosen_logps"], data["ref_rejected_logps"]])

    first = scores("shared", 10000.0)
    stale = scores("shared", 7.0)
    oracle = scores("fresh", 7.0)
    assert (first - oracle).abs().max() > 1e-2  # the setting changes these scores, far above the atol below
    # Two separately loaded models: a runner's CPU kernels may round them apart in the last bits.
    torch.testing.assert_close(stale, oracle, rtol = 0, atol = 1e-4)
    assert torch.equal(scores("shared", 10000.0), first)  # a repeat still hits the cache


@pytest.mark.parametrize("tie", [False, True], ids = ["untied", "tied"])
def test_lora_reload_after_trimming_vocab_padding(tmp_path, tie):
    """resize_model_vocab below the checkpoint's rows (padding trimmed to the tokenizer) saves smaller tables in the
    adapter; reloading the adapter directory rebuilt the larger base and PEFT refused the sizes."""
    from unsloth_zoo.cpu import loader

    rows = V - 6
    path = _fixture(tmp_path / "tiny", tokens = rows, tie = tie)
    model, tokenizer = _load(path, full_finetuning = False, resize_model_vocab = rows)
    assert len(tokenizer) == rows
    model = loader.FastCPUModel.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = ["q_proj", "v_proj"],
                                               use_gradient_checkpointing = False)
    _sft(model, tokenizer, tmp_path)
    ids = torch.tensor([[1, 4, 5, 6, 7, rows - 1]])
    with torch.no_grad():
        trained = model(input_ids = ids).logits.clone()
    out = tmp_path / "adapter"
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    reloaded, tokenizer = _load(str(out), full_finetuning = False)
    assert reloaded.get_input_embeddings().num_embeddings == rows
    with torch.no_grad():
        torch.testing.assert_close(reloaded(input_ids = ids).logits, trained, rtol = 0, atol = 1e-6)


def test_precomputed_implicit_reference_keeps_load_time_rope(tmp_path):
    """TRL 0.29 - 1.1 DPO reloads the implicit reference and scores it inside __init__ under
    precompute_ref_log_probs: the scores must use the policy's load-time RoPE scaling."""
    import copy

    import transformers
    import trl
    from datasets import Dataset

    rope = {"rope_type": "linear", "factor": 4.0}
    if int(transformers.__version__.split(".")[0]) >= 5:
        rope["rope_theta"] = 10000.0
    path = _fixture(tmp_path / "tiny")
    rows = _rows("DPO")

    def scores(folder, explicit):
        model, tokenizer = _load(path, rope_scaling = dict(rope))
        trainer = trl.DPOTrainer(
            model = model, ref_model = copy.deepcopy(model) if explicit else None, processing_class = tokenizer,
            train_dataset = Dataset.from_list(rows),
            args = _config("DPO", tmp_path / folder, precompute_ref_log_probs = True, max_length = None),
        )
        data = trainer.train_dataset
        if "ref_chosen_logps" not in data.column_names:
            pytest.skip("this TRL scores the reference lazily, after the RoPE sync")
        return torch.tensor([data["ref_chosen_logps"], data["ref_rejected_logps"]])

    # Two separately loaded models: a runner's CPU kernels may round them apart in the last bits (CI saw equal
    # four-decimal scores fail torch.equal). A dropped RoPE sync moves these scores by ~0.25, far above atol.
    torch.testing.assert_close(scores("implicit", False), scores("explicit", True), rtol = 0, atol = 1e-4)
