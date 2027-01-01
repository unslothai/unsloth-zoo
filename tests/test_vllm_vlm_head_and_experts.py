# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The training copy of a vision model keeps vLLM's own output head, and its experts in the layout training uses."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

TEXT = dict(
    vocab_size = 64, hidden_size = 32, intermediate_size = 48, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, head_dim = 8, max_position_embeddings = 64,
)
QWEN_VISION = dict(
    hidden_size = 32, intermediate_size = 48, depth = 2, num_heads = 4, out_hidden_size = 32, patch_size = 4,
    temporal_patch_size = 2, spatial_merge_size = 2, num_position_embeddings = 16, deepstack_visual_indexes = [0],
)


def _mistral3():
    return transformers.Mistral3Config(
        text_config = dict(model_type = "mistral", **TEXT),
        vision_config = dict(
            model_type = "pixtral", hidden_size = 32, intermediate_size = 48, num_hidden_layers = 2,
            num_attention_heads = 4, head_dim = 8, image_size = 16, patch_size = 4,
        ),
        image_token_index = 5,
    )


def _qwen3_vl_moe():
    text = dict(
        TEXT, moe_intermediate_size = 24, num_experts = 4, num_experts_per_tok = 2,
        rope_parameters = dict(rope_type = "default", rope_theta = 10000.0, mrope_section = [2, 1, 1]),
    )
    return transformers.Qwen3VLMoeConfig(
        text_config = text, vision_config = QWEN_VISION, image_token_id = 5, video_token_id = 6,
        vision_start_token_id = 7, vision_end_token_id = 8,
    )


@pytest.mark.parametrize("make,outer,text", [
    (_mistral3, True, False),  # Mistral Small 3.2 as transformers 5 reads it
    (_mistral3, False, False),
    (_qwen3_vl_moe, False, True),  # Qwen3-VL-30B-A3B as transformers 5 reads it
])
def test_rebuilt_vision_model_matches(monkeypatch, make, outer, text):
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("the tiny configs use transformers 5 names")
    from unsloth_zoo import vllm_utils
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    config = make()
    config.tie_word_embeddings, config.text_config.tie_word_embeddings = outer, text
    if make is _qwen3_vl_moe:
        from unsloth_zoo.temporary_patches.qwen3_vl_moe import patch_qwen3_vl_moe
        patch_qwen3_vl_moe()
    name = "Mistral3ForConditionalGeneration" if make is _mistral3 else "Qwen3VLMoeForConditionalGeneration"
    config.architectures = [name]
    torch.manual_seed(0)
    hf = getattr(transformers, name)._from_config(config, dtype = torch.float32).eval()
    hf.lm_head.weight = torch.nn.Parameter(torch.randn_like(hf.lm_head.weight))  # the checkpoint has its own head
    with torch.no_grad():
        for param in hf.parameters():
            param.normal_(0, 0.05)
    shared = {}
    for key, value in hf.state_dict().items():
        if key.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            assert hf.get_submodule(key.rpartition(".")[0])._unsloth_grouped_mm_format
            value = value.transpose(1, 2).contiguous()  # vLLM keeps [expert, out, in]
        shared[key] = value
    rebuilt = vllm_utils.convert_vllm_to_huggingface(dict(shared), config, dtype = torch.float32, is_vision_model = True)
    expected = dict(hf.named_parameters())
    for key, param in rebuilt.named_parameters():
        assert torch.equal(param, expected[key]), key
        if ".experts." in key:
            assert param.data_ptr() == shared[key].data_ptr(), key  # a view, no copy
    ids = torch.randint(10, 64, (1, 12), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(input_ids = ids).logits, hf(input_ids = ids).logits, rtol = 1e-4, atol = 1e-4)


@pytest.mark.parametrize("own_head", [True, False])
def test_new_tokens_keep_the_head_of_mistral_small_3(own_head):
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("transformers 4 asks the text config")
    from unsloth_zoo.patching_utils import _untie_config_of_separate_head
    config = _mistral3()
    config.tie_word_embeddings, config.text_config.tie_word_embeddings = True, False
    model = transformers.Mistral3ForConditionalGeneration._from_config(config, dtype = torch.float32)
    if own_head:
        model.lm_head.weight = torch.nn.Parameter(torch.randn_like(model.lm_head.weight))
    head = model.lm_head.weight.detach().clone()
    assert _untie_config_of_separate_head(model) is own_head
    model.resize_token_embeddings(70, mean_resizing = False)
    assert torch.equal(model.lm_head.weight[:64], head)
    assert (model.lm_head.weight is model.get_input_embeddings().weight) is not own_head


class _LongTokenizer:
    chat_template, pad_token_id = None, 0

    def __len__(self):
        return 70


@pytest.mark.parametrize("offloaded", [(), ("lm_head",), ("lm_head", "model.language_model.embed_tokens")])
@pytest.mark.parametrize("own_head", [True, False])
def test_loaded_mistral_small_3_grows_saves_and_reloads_its_head(tmp_path, own_head, offloaded):
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("the tiny configs use transformers 5 names")
    pytest.importorskip("bitsandbytes")
    hooks = pytest.importorskip("accelerate.hooks")
    from unsloth_zoo.patching_utils import patch_model_and_tokenizer
    config = _mistral3()
    config.tie_word_embeddings, config.text_config.tie_word_embeddings = True, False
    cls = transformers.Mistral3ForConditionalGeneration
    model = cls._from_config(config, dtype = torch.float32)
    if own_head:
        model.lm_head.weight = torch.nn.Parameter(torch.randn_like(model.lm_head.weight))
    head = model.lm_head.weight.detach().clone()
    model.save_pretrained(tmp_path / "base")
    model = cls.from_pretrained(tmp_path / "base", dtype = torch.float32)
    for name in offloaded:
        module = model.get_submodule(name)
        weights = {key: value.clone() for key, value in module.state_dict().items()}
        hooks.attach_align_device_hook(module, execution_device = "cpu", offload = True, weights_map = weights)
    model, _ = patch_model_and_tokenizer(model, _LongTokenizer())
    assert model.config.tie_word_embeddings is not own_head
    if offloaded:
        return
    assert torch.equal(model.lm_head.weight[:64], head)
    model.save_pretrained(tmp_path / "grown")
    again = cls.from_pretrained(tmp_path / "grown", dtype = torch.float32)
    assert again.lm_head.weight.shape[0] == 70 and torch.equal(again.lm_head.weight[:64], head)
    assert (again.lm_head.weight is again.get_input_embeddings().weight) is not own_head
