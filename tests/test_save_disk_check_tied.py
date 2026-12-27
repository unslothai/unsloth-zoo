# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import torch
def test_disk_check_does_not_refuse_a_tied_save_that_fits(tmp_path, monkeypatch):
    import shutil
    import transformers
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo import saving_utils

    cfg = transformers.Qwen2Config(
        vocab_size = 8192, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, tie_word_embeddings = True,
    )
    model = transformers.Qwen2ForCausalLM(cfg).to(torch.bfloat16)
    model.tie_weights()
    model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj"]))
    emb = model.base_model.model.model.embed_tokens.weight
    weights = sum(p.nbytes for p in model.base_model.model.state_dict().values()) - emb.nbytes
    free = int((weights + emb.nbytes // 2) / 0.95)  # room for the save, not for a second embedding
    monkeypatch.setattr(shutil, "disk_usage", lambda path: (2 * free, free, free))
    out = saving_utils.prepare_saving(model, str(tmp_path), output_dtype = torch.bfloat16)
    assert out[8] < free


def test_a_merge_into_its_own_temporary_base_needs_room_for_one_shard(tmp_path, monkeypatch):
    import glob
    import os
    import shutil

    import pytest
    import transformers
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file

    import _merge_e2e_helpers as H
    from unsloth_zoo.saving_utils import merge_and_overwrite_lora

    H.set_offline_cpu_env()
    cfg = transformers.LlamaConfig(
        vocab_size = 256, hidden_size = 64, intermediate_size = 256, num_hidden_layers = 4,
        num_attention_heads = 4, num_key_value_heads = 2, tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg).to(torch.bfloat16)
    base, out = str(tmp_path / "base"), str(tmp_path / "out")
    model.save_pretrained(base, max_shard_size = "100KB")
    shards = [os.path.getsize(f) for f in glob.glob(base + "/*.safetensors")]
    assert len(shards) > 3
    model.config._name_or_path = base
    model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "down_proj"], init_lora_weights = False))

    def read(folder):
        # Cloned: the merge writes through the mapped file.
        return {k: v.clone() for f in glob.glob(folder + "/*.safetensors") for k, v in load_file(f).items()}

    H.run_merge(model, base, out, save_dtype = None)
    expected, before = read(out), read(base)
    shutil.rmtree(out)
    free = int(max(shards) / 0.95) + 4096
    assert free < sum(shards) / 2
    monkeypatch.setattr(shutil, "disk_usage", lambda path: (2 * free, free, free))
    for folder in (out, base):  # a user's own base keeps the full check
        with pytest.raises(RuntimeError, match = "no disk space left"):
            H.run_merge(model, base, folder, save_dtype = None)

    def resolver(*args, **kwargs):
        return base

    resolver.is_temporary_copy = True
    with pytest.raises(RuntimeError, match = "no disk space left"):
        merge_and_overwrite_lora(resolver, model, None, out, save_method = "merged_16bit")
    merge_and_overwrite_lora(resolver, model, None, base, save_method = "merged_16bit")
    got = read(base)
    assert got.keys() == expected.keys()
    assert all(torch.equal(got[k], expected[k]) for k in got)
    assert not all(torch.equal(got[k], before[k]) for k in got)
