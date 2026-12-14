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


def _fixture(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(
        vocab_size = V, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 256,
        bos_token_id = 1, eos_token_id = 2, pad_token_id = 0, tie_word_embeddings = False,
    )).save_pretrained(path)
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{str(i): i for i in range(4, V)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>", unk_token = "<unk>",
    ).save_pretrained(path)
    return str(path)


def _load(path):
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults

    install_cpu_training_defaults()
    return loader.FastCPUModel.from_pretrained(path, dtype = torch.float32, full_finetuning = True, load_in_4bit = False)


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
                  max_steps = 1, dataset_num_proc = None, disable_tqdm = True)
    values.update(extra)
    fields = {f.name for f in dataclasses.fields(config_cls)}
    return config_cls(**{k: v for k, v in values.items() if k in fields})


@pytest.mark.parametrize("kind", ["DPO", "KTO"])
def test_implicit_reference_is_the_trained_policy(tmp_path, kind):
    import trl
    from datasets import Dataset

    trainer_cls = getattr(trl, f"{kind}Trainer")
    if "create_model_from_path" not in inspect.unwrap(trainer_cls.__init__).__code__.co_names:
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
    for key, value in policy.items():
        assert torch.equal(reference[key], value), key
        assert reference[key].data_ptr() != model.state_dict()[key].data_ptr(), key

    # An explicit reference is the caller's: the original checkpoint stays as it was.
    explicit = type(model).from_pretrained(path, dtype = torch.float32)
    trainer = trainer_cls(model = model, ref_model = explicit, args = _config(kind, tmp_path),
                          train_dataset = dataset, processing_class = tokenizer)
    for key, value in trainer.ref_model.state_dict().items():
        assert torch.equal(value, original[key]), key


def _reward(completions, **kwargs):
    return [float(len(c)) for c in completions]


def _rl_config(kind, tmp_path, **extra):
    import trl

    config_cls = getattr(trl, f"{kind}Config")
    values = dict(output_dir = str(tmp_path / "out"), per_device_train_batch_size = 4, num_generations = 2,
                  max_completion_length = 4, beta = 0.1, report_to = "none", use_cpu = True, bf16 = False,
                  fp16 = False, max_steps = 1, use_vllm = False, disable_tqdm = True)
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
        if positional:  # reward_funcs sits where DPO's ref_model does
            return trainer_cls(model, [_reward], **kwargs)
        return trainer_cls(model = model, reward_funcs = [_reward], **kwargs)

    reference = build().ref_model.state_dict()
    assert reference.keys() == policy.keys()
    for key, value in policy.items():
        assert torch.equal(reference[key], value), key
        assert reference[key].data_ptr() != model.state_dict()[key].data_ptr(), key
    # beta = 0 builds no reference at all.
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
