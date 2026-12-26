# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""DistilBERT's `classifier` is a suffix of `pre_classifier`."""

from __future__ import annotations

import pytest
import torch

import _merge_e2e_helpers as H
from unsloth_zoo import saving_utils


@pytest.fixture(autouse = True)
def _merge_on_the_cpu(monkeypatch):
    monkeypatch.setattr(saving_utils, "_active_merge_device", lambda: "cpu")


def test_sharded_distilbert_classifier_merge_keeps_pre_classifier(tmp_path):
    H.set_offline_cpu_env()
    if not H.family_available("distilbert"):
        pytest.skip("distilbert unavailable in this transformers")
    from peft import LoraConfig, get_peft_model
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "out")
    config = DistilBertConfig(vocab_size = 64, dim = 32, hidden_dim = 64, n_layers = 2, n_heads = 2)
    torch.manual_seed(H.SEED)
    DistilBertForSequenceClassification(config).save_pretrained(base_dir, max_shard_size = "1KB")
    model = DistilBertForSequenceClassification.from_pretrained(base_dir)
    peft_model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_lin", "v_lin"], task_type = "SEQ_CLS"))
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name or "modules_to_save" in name:
                param.add_(torch.randn_like(param) * 0.2)
    peft_model.eval()
    input_ids = torch.tensor([[1, 5, 9, 3]])
    with torch.no_grad():
        want = peft_model(input_ids = input_ids).logits

    H.run_merge(peft_model, base_dir, out_dir, save_dtype = None)

    merged = DistilBertForSequenceClassification.from_pretrained(out_dir).eval()
    with torch.no_grad():
        got = merged(input_ids = input_ids).logits
    torch.testing.assert_close(got, want)
