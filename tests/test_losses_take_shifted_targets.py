# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Context parallelism cuts rows after it shifted the targets: every rewritten loss must use `shift_labels`, or each
cut loses one target."""

import textwrap

import pytest
import torch
from _compiled_module_names import fused_loss_header_names
from test_fused_ast_fallback import CLVP, MAMBA, H, V, _model, _ns

from unsloth_zoo import compiler
from unsloth_zoo.fused_losses import cross_entropy_loss
from unsloth_zoo.fused_losses.ast_rewriter import rewrite_forward_source_spliced

_HEAD = """
    def forward(self, hidden_states=None, labels=None, attention_mask=None, logits_to_keep=0, **kwargs):
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
"""
# transformers 4.57 to 5.5 Qwen3VLForConditionalGeneration, Qwen3_5, Glm4v: no kwargs for the loss.
NO_KWARGS = _HEAD + """            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size)

        return loss, logits
"""
# transformers 5.5 Gemma4ForConditionalGeneration, and Gemma 3 up to 5.16: an own loss with the mask.
OWN_LOSS = _HEAD + """            # Upcast to float if we need to compute the loss to avoid potential precision issues
            logits = logits.float()
            shift_logits = logits[..., :-1, :]
            shift_labels = labels[..., 1:]
            if attention_mask is not None:
                # we use the input attention mask to shift the logits and labels, because it is 2D.
                # we also crop attn mask in case it is longer, which happens in PrefixTuning with peft
                shift_attention_mask = attention_mask[:, -shift_logits.shape[1] :].to(logits.device)
                shift_logits = shift_logits[shift_attention_mask.to(logits.device) != 0].contiguous()
                shift_labels = shift_labels[shift_attention_mask.to(shift_labels.device) != 0].contiguous()
            else:
                shift_logits = shift_logits.contiguous()
                shift_labels = shift_labels.contiguous()
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()

            flat_logits = shift_logits.view(-1, self.config.text_config.vocab_size)
            flat_labels = shift_labels.view(-1).to(shift_logits.device)
            loss = loss_fct(flat_logits, flat_labels)

        return loss, logits
"""


def _by_compiler(source):
    return compiler.apply_fused_lm_head(compiler.fixup_fused_lm_head(source), "Model")


def _by_rewriter(source):
    new, _ = rewrite_forward_source_spliced(source)
    return new, new is not None


@pytest.mark.parametrize("kernel", ["chunked", "whole", "trained_head"])
@pytest.mark.parametrize("return_logits", ["0", "1"])
@pytest.mark.parametrize(
    "rewrite, source",
    [
        (_by_compiler, NO_KWARGS),
        (_by_compiler, OWN_LOSS),
        (_by_rewriter, NO_KWARGS),
        (_by_rewriter, MAMBA),
        (_by_rewriter, CLVP),
    ],
    ids = ["compiler-no_kwargs", "compiler-own_loss", "rewriter-no_kwargs", "rewriter-shifted_ce",
           "rewriter-other_logits_name"],
)
def test_the_target_at_a_cut_is_trained(rewrite, source, return_logits, kernel, monkeypatch):
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", return_logits)
    monkeypatch.setattr(cross_entropy_loss, "_CHUNKED_CE", kernel != "whole")
    new, done = rewrite(source)
    assert done
    scope = {
        **_ns(), **fused_loss_header_names(), "nn": torch.nn, "UNSLOTH_ENABLE_CCE": False,
        "HAS_CUT_CROSS_ENTROPY": False, "UNSLOTH_COMPILE_DISABLE": True, "unsloth_training_stance": lambda: None,
    }
    new = textwrap.dedent(new)
    exec(new[new.index("def forward"):], scope)
    model = _model(None)
    if kernel == "trained_head":  # a LoRA on the head goes through the module
        lora = pytest.importorskip("peft.tuners.lora")
        config = pytest.importorskip("peft").LoraConfig(r = 2, lora_alpha = 2, init_lora_weights = False)
        model.lm_head = lora.Linear(model.lm_head, "default", config = config, r = 2, lora_alpha = 2, init_lora_weights = False)
    head, norm = model.lm_head, model.final_norm if source is CLVP else torch.nn.Identity()
    torch.manual_seed(1)
    hidden, ids, count = torch.randn(2, 10, H), torch.randint(0, V, (2, 10)), torch.tensor(18)
    targets = torch.nn.functional.pad(ids, (0, 1), value = -100)[:, 1:]
    want = torch.nn.functional.cross_entropy(
        head(norm(hidden)).flatten(0, 1), targets.flatten(), ignore_index = -100, reduction = "sum"
    ) / count
    whole = sum(
        scope["forward"](
            model, hidden_states = hidden[:, part], labels = ids[:, part], attention_mask = torch.ones_like(ids)[:, part],
            shift_labels = targets[:, part].contiguous(), num_items_in_batch = count,
        )[0]
        for part in (slice(0, 5), slice(5, 10))
    )
    torch.testing.assert_close(whole, want, rtol = 1e-5, atol = 1e-6)
