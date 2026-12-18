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


import pytest
import torch

V = 128


@pytest.fixture(scope = "module")
def fixture_dir(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    path = str(tmp_path_factory.mktemp("tiny_residual"))
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size = V, hidden_size = 64, num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 2,
        head_dim = 16, intermediate_size = 128, max_position_embeddings = 64, bos_token_id = 1, eos_token_id = 2,
        pad_token_id = 0, tie_word_embeddings = False))
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(8.0)
    model.save_pretrained(path)
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, V)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                            unk_token = "<unk>", model_input_names = ["input_ids", "attention_mask"]).save_pretrained(path)
    return path


IDS = torch.tensor([[5, 17, 33, 44, 61, 9, 23, 70]])
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def _load(path, init, **kwargs):
    from unsloth_zoo.cpu import loader

    model, tok = loader.FastCPUModel.from_pretrained(path, dtype = torch.float32, load_in_4bit = False)
    model = loader.FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = TARGETS,
                                               init_lora_weights = init, random_state = 0, **kwargs)
    return model, tok


def _logits(model, disabled = False):
    model.eval()
    with torch.no_grad():
        if disabled:
            with model.disable_adapter():
                return model(input_ids = IDS).logits.float()
        return model(input_ids = IDS).logits.float()


def _gap(a, b):
    return (a - b).abs().max().item()


@pytest.mark.parametrize("init", ["pissa_niter_4", "olora"])
def test_reference_is_initial_model(fixture_dir, init, monkeypatch):
    model, _ = _load(fixture_dir, init)
    assert any(getattr(m, "_unsloth_initial_lora", None) for m in model.modules())
    policy = _logits(model)
    assert _gap(_logits(model, disabled = True), policy) < 1e-3
    assert _gap(_logits(model), policy) == 0.0
    monkeypatch.setenv("UNSLOTH_REF_INITIAL_LORA", "0")
    assert _gap(_logits(model, disabled = True), policy) > 1e-1


def test_reference_keeps_initial_scale(fixture_dir):
    model, _ = _load(fixture_dir, "pissa_niter_4")
    initial = _logits(model)
    for m in model.modules():
        if hasattr(m, "set_scale") and getattr(m, "_unsloth_initial_lora", None):
            m.set_scale("default", 3.0)
    assert _gap(_logits(model), initial) > 1e-1
    assert _gap(_logits(model, disabled = True), initial) < 1e-3
    assert _gap(_logits(model), initial) > 1e-1


def test_default_init_takes_no_snapshot(fixture_dir):
    model, _ = _load(fixture_dir, True)
    assert not any(getattr(m, "_unsloth_initial_lora", None) for m in model.modules())


def _reward(completions, **kwargs):
    return [float(len(c)) for c in completions]


@pytest.mark.parametrize("init", ["default", "pissa_niter_4", "olora"])
@pytest.mark.parametrize("kind", ["grpo", "rloo"])
def test_rl_kl_is_zero_at_lr_zero(fixture_dir, init, kind, tmp_path):
    trl = pytest.importorskip("trl")
    from datasets import Dataset
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults

    install_cpu_training_defaults()
    Config, Trainer = (trl.GRPOConfig, trl.GRPOTrainer) if kind == "grpo" else (trl.RLOOConfig, trl.RLOOTrainer)
    model, tok = _load(fixture_dir, True if init == "default" else init)
    kw = dict(output_dir = str(tmp_path), use_cpu = True, bf16 = False, fp16 = False, use_vllm = False, beta = 0.04,
              learning_rate = 0.0, num_generations = 2, max_completion_length = 6, per_device_train_batch_size = 2,
              max_steps = 2, logging_steps = 1, report_to = "none", save_strategy = "no", disable_tqdm = True, seed = 0)
    fields = Config.__dataclass_fields__
    if "max_prompt_length" in fields:
        kw["max_prompt_length"] = 16
    data = Dataset.from_list([{"prompt": f"w{10 + k} w{20 + k}"} for k in range(4)])
    trainer = Trainer(model = model, reward_funcs = [_reward], processing_class = tok,
                      args = Config(**{k: v for k, v in kw.items() if k in fields}), train_dataset = data)
    # Newer TRL copies "default" into a frozen "ref" adapter, which is the initial model by construction.
    # Drop it so the reference runs through disable_adapter(), the path the residual snapshot fixes.
    if "ref" in model.peft_config:
        model.delete_adapter("ref")
    trainer.train()
    kl = [float(h["kl"]) for h in trainer.state.log_history if "kl" in h]
    assert kl, trainer.state.log_history
    assert "ref" not in model.peft_config, list(model.peft_config)
    assert max(kl) < 1e-4, (init, kind, kl)


@pytest.mark.parametrize("init", ["default", "pissa_niter_4", "olora"])
def test_dpo_loss_is_log2_at_lr_zero(fixture_dir, init, tmp_path):
    trl = pytest.importorskip("trl")
    from datasets import Dataset
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults

    install_cpu_training_defaults()
    model, tok = _load(fixture_dir, True if init == "default" else init)
    kw = dict(output_dir = str(tmp_path), use_cpu = True, bf16 = False, fp16 = False, learning_rate = 0.0, beta = 0.1,
              per_device_train_batch_size = 2, max_steps = 2, logging_steps = 1, report_to = "none",
              save_strategy = "no", disable_tqdm = True, seed = 0, max_length = 16)
    fields = trl.DPOConfig.__dataclass_fields__
    data = Dataset.from_list([{"prompt": f"w{10 + k} w{20 + k}", "chosen": f" w{30 + k} w5",
                               "rejected": f" w{40 + k} w6"} for k in range(4)])
    trainer = trl.DPOTrainer(model = model, args = trl.DPOConfig(**{k: v for k, v in kw.items() if k in fields}),
                             processing_class = tok, train_dataset = data)
    trainer.train()
    loss = [float(h["loss"]) for h in trainer.state.log_history if "loss" in h]
    assert loss and max(abs(x - 0.6931) for x in loss) < 1e-3, (init, loss)


def test_lora_ga_saves_relative_to_original_base(fixture_dir, tmp_path):
    from peft import LoraConfig, PeftModel, preprocess_loraga
    from peft import LoraGAConfig
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.cpu import loader

    model, _ = loader.FastCPUModel.from_pretrained(fixture_dir, dtype = torch.float32, load_in_4bit = False)
    ga = LoraGAConfig()
    config = LoraConfig(r = 4, lora_alpha = 8, target_modules = TARGETS, init_lora_weights = "lora_ga",
                        lora_ga_config = ga)

    def train_step():
        torch.manual_seed(0)
        for _ in range(2):
            ids = torch.randint(4, V, (2, 8))
            model(input_ids = ids, labels = ids).loss.backward()

    preprocess_loraga(model, config, train_step)
    model = loader.FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = TARGETS,
                                               init_lora_weights = "lora_ga", lora_ga_config = ga)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.add_(torch.randn_like(p) * 0.05)
    trained = _logits(model)
    model.save_pretrained(str(tmp_path / "adapter"))
    base = AutoModelForCausalLM.from_pretrained(fixture_dir, dtype = torch.float32)
    reloaded = PeftModel.from_pretrained(base, str(tmp_path / "adapter"))
    assert _gap(_logits(reloaded), trained) < 1e-3
