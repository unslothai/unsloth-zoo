# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU route: use_gradient_checkpointing = False must hold for DPO / KTO / GRPO / RLOO too. TRL's configs default
gradient_checkpointing to True, and the Trainer re-enables checkpointing on the model from that flag. "unsloth" turns it
off when the activations fit in RAM (test_cpu_preference_auto_gc.py)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
trl = pytest.importorskip("trl")


def _tiny(tmp_path):
    import tokenizers
    import transformers

    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64,
        bos_token_id = 1, eos_token_id = 2, pad_token_id = 0,
    ))
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 64)}}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>",
                                               eos_token = "</s>", unk_token = "<unk>")
    # A real checkpoint path: TRL builds the implicit reference model from config._name_or_path.
    model.save_pretrained(tmp_path / "fixture")
    tok.save_pretrained(tmp_path / "fixture")
    return transformers.LlamaForCausalLM.from_pretrained(tmp_path / "fixture"), tok


@pytest.mark.parametrize("choice, expected", [(False, False), ("unsloth", False), (True, True)])
def test_dpo_honours_gradient_checkpointing_choice(tmp_path, choice, expected):
    from datasets import Dataset

    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults

    install_cpu_training_defaults()
    model, tok = _tiny(tmp_path)
    # What the CPU loader / get_peft_model record for the user's use_gradient_checkpointing.
    model._unsloth_cpu_gradient_checkpointing = choice
    rows = Dataset.from_list(
        [{"prompt": f"w{5 + i} w6", "chosen": f" w{20 + i} </s>", "rejected": f" w{40 + i} </s>"} for i in range(4)]
    )
    args = trl.DPOConfig(output_dir = str(tmp_path / "out"), use_cpu = True, per_device_train_batch_size = 2,
                         max_steps = 1, max_length = 32, report_to = "none", save_strategy = "no",
                         bf16 = False, fp16 = False, gradient_checkpointing = True)
    trainer = trl.DPOTrainer(model = model, ref_model = None, args = args, train_dataset = rows, processing_class = tok)
    if choice == "unsloth":
        trainer.train()  # decided there
    assert bool(args.gradient_checkpointing) is expected, (choice, args.gradient_checkpointing)


@pytest.mark.parametrize("outer, inner, expected", [(True, False, True), (False, True, False), (None, False, False)])
def test_newest_choice_on_wrapper_wins(tmp_path, outer, inner, expected):
    peft = pytest.importorskip("peft")
    from datasets import Dataset

    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults

    install_cpu_training_defaults()
    model, tok = _tiny(tmp_path)
    # Load-time choice on the inner model; for_training on the PeftModel records a newer one on the wrapper.
    model._unsloth_cpu_gradient_checkpointing = inner
    model = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    if outer is not None:
        model._unsloth_cpu_gradient_checkpointing = outer
    rows = Dataset.from_list(
        [{"prompt": f"w{5 + i} w6", "chosen": f" w{20 + i} </s>", "rejected": f" w{40 + i} </s>"} for i in range(4)]
    )
    args = trl.DPOConfig(output_dir = str(tmp_path / "out"), use_cpu = True, per_device_train_batch_size = 2,
                         max_steps = 1, max_length = 32, report_to = "none", save_strategy = "no",
                         bf16 = False, fp16 = False, gradient_checkpointing = True)
    trl.DPOTrainer(model = model, ref_model = None, args = args, train_dataset = rows, processing_class = tok)
    assert bool(args.gradient_checkpointing) is expected, (outer, inner, args.gradient_checkpointing)
