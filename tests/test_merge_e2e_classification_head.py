# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Shape checks pass on a randomly initialised head, so compare bits."""

from __future__ import annotations

import json
import os

import pytest
import torch

import _merge_e2e_helpers as H

LABELS = {0: "neg", 1: "neu", 2: "pos", 3: "mixed", 4: "other"}


def _labels(num_labels):
    """A short id2label would silently redefine num_labels."""
    return {i: LABELS.get(i, f"label_{i}") for i in range(num_labels)}


def _distinct_head(out_features, in_features):
    """No random initialiser produces this head, so a re-init cannot pass by luck."""
    return torch.arange(out_features * in_features, dtype=torch.float32).reshape(
        out_features, in_features) / 97.0


def _build_seqcls_case(tmp_path, *, num_labels=5, dtype=torch.float32, labels=True):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    if not H.family_available("llama"):
        pytest.skip("llama unavailable")

    base = str(tmp_path / "base")
    spec = H.make_spec("llama")
    torch.manual_seed(H.SEED)
    AutoModelForCausalLM.from_config(spec.config).to(torch.float32).save_pretrained(
        base, safe_serialization=True)

    config = AutoConfig.from_pretrained(base)
    config.num_labels = num_labels
    if labels:
        config.id2label = _labels(num_labels)
        config.label2id = {v: k for k, v in config.id2label.items()}
        config.problem_type = "single_label_classification"
    torch.manual_seed(H.SEED)
    model = AutoModelForSequenceClassification.from_config(config).to(torch.float32)
    model.config._name_or_path = base

    peft_model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "v_proj"], modules_to_save=["score"],
        task_type="SEQ_CLS"))
    H.seed_lora(peft_model)

    head = _distinct_head(num_labels, spec.config.hidden_size)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if name.endswith("score.modules_to_save.default.weight"):
                param.copy_(head)

    out = str(tmp_path / "out")
    H.run_merge(peft_model, base, out, save_dtype=dtype)
    return base, out, head


def _exported_config(out):
    with open(os.path.join(out, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def test_trained_head_survives_the_merge(tmp_path):
    from transformers import AutoModelForSequenceClassification

    _, out, head = _build_seqcls_case(tmp_path)

    written = H.read_safetensors_dir(out)
    assert "score.weight" in written, sorted(written)

    reloaded, info = AutoModelForSequenceClassification.from_pretrained(
        out, output_loading_info=True, local_files_only=True)
    assert [k for k in info["missing_keys"] if "score" in k] == []
    assert torch.equal(reloaded.score.weight.detach().float(), head)


def test_label_maps_and_architecture_follow_the_head(tmp_path):
    _, out, _ = _build_seqcls_case(tmp_path)

    data = _exported_config(out)
    assert data["architectures"] == ["LlamaForSequenceClassification"]
    assert data["id2label"] == {str(k): v for k, v in _labels(5).items()}
    assert data["label2id"] == {v: k for k, v in _labels(5).items()}
    assert data["problem_type"] == "single_label_classification"


@pytest.mark.parametrize("base_pad", [None, 7], ids=["base-has-none", "base-has-another"])
@pytest.mark.parametrize("base_class", ["AutoModelForCausalLM", "AutoModelForSequenceClassification"])
def test_a_padded_batch_scores_the_same_after_the_merge(tmp_path, base_class, base_pad):
    """The head reads the last token that is not config.pad_token_id."""
    import transformers
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    if not H.family_available("llama"):
        pytest.skip("llama unavailable")
    base, out = str(tmp_path / "base"), str(tmp_path / "out")
    config = H.make_spec("llama").config
    config.pad_token_id = base_pad
    torch.manual_seed(H.SEED)
    getattr(transformers, base_class).from_config(config).save_pretrained(base)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(base)
    model.config._name_or_path = base
    model.config.pad_token_id = 9
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj"], task_type="SEQ_CLS")).eval()
    H.seed_lora(peft_model)
    ids = torch.tensor([[5, 3, 11, 12], [5, 3, 9, 9]])
    mask = (ids != 9).long()
    with torch.no_grad():
        want = peft_model(ids, attention_mask=mask).logits

    H.run_merge(peft_model, base, out, save_dtype=torch.float32)

    reloaded = transformers.AutoModelForSequenceClassification.from_pretrained(out, local_files_only=True).eval()
    with torch.no_grad():
        assert torch.allclose(reloaded(ids, attention_mask=mask).logits, want, atol=1e-5)


class _LiveModel(torch.nn.Module):
    def __init__(self, config, head):
        super().__init__()
        self.config = config
        module = torch.nn.Linear(2, 2)
        module.modules_to_save = torch.nn.ModuleDict()
        setattr(self, head, module)


def _config_after_the_merge(tmp_path, config, head="score"):
    from unsloth_zoo.saving_utils import _carry_over_trained_head_config

    base = {"model_type": "x", "pad_token_id": 1, "text_config": {"model_type": "x_text", "pad_token_id": 2}}
    (tmp_path / "config.json").write_text(json.dumps(base), encoding="utf-8")
    _carry_over_trained_head_config(str(tmp_path), _LiveModel(config, head))
    data = _exported_config(str(tmp_path))
    return data["pad_token_id"], data["text_config"]["pad_token_id"]


@pytest.mark.parametrize("root, text, want", [
    (9, None, (9, 9)), (None, 9, (9, 9)), (8, 9, (8, 9)), (None, None, (1, 2)),
])
def test_the_padding_id_reaches_a_nested_text_config(tmp_path, root, text, want):
    """Qwen3.5 and Gemma 3 read it from text_config."""
    from types import SimpleNamespace

    nested = SimpleNamespace(pad_token_id=text)
    config = SimpleNamespace(pad_token_id=root, text_config=nested, get_text_config=lambda: nested)
    assert _config_after_the_merge(tmp_path, config) == want


def test_a_text_only_load_writes_the_padding_id_to_both_places(tmp_path):
    from types import SimpleNamespace

    flat = SimpleNamespace(pad_token_id=9)
    flat.get_text_config = lambda: flat
    assert _config_after_the_merge(tmp_path, flat) == (9, 9)


def test_a_trained_projection_that_is_no_classifier_keeps_the_padding_id(tmp_path):
    from types import SimpleNamespace

    assert _config_after_the_merge(tmp_path, SimpleNamespace(pad_token_id=9), "embedding_proj_layer") == (1, 2)


def test_the_head_bias_travels_with_its_weight():
    """Unit level because Llama builds score with bias=False."""
    import collections
    from unsloth_zoo.saving_utils import LoraStats, _unbacked_trained_tensors

    class _BiasedHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.modules_to_save = torch.nn.ModuleDict(
                {"default": torch.nn.Linear(4, 3, bias=True)})

    stats = LoraStats(None, None, None, 0)
    stats.module = _BiasedHead()
    lora_weights = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    lora_weights["score"] = stats

    found = _unbacked_trained_tensors(lora_weights, {"model.embed_tokens.weight"},
                                      "LlamaForCausalLM")
    assert set(found) == {"score.weight", "score.bias"}
    assert tuple(found["score.bias"].shape) == (3,)


@pytest.mark.parametrize("num_labels", [2, 3, 5, 17])
def test_any_label_count_round_trips(tmp_path, num_labels):
    from transformers import AutoModelForSequenceClassification

    _, out, head = _build_seqcls_case(tmp_path, num_labels=num_labels)
    reloaded = AutoModelForSequenceClassification.from_pretrained(out, local_files_only=True)
    assert reloaded.config.num_labels == num_labels
    assert torch.equal(reloaded.score.weight.detach().float(), head)

@pytest.mark.parametrize("labels", [
    {0: "spam", 1: "ham"},
    {0: "spam", 1: "ham", 2: "other"},
], ids=["relabelled", "resized"])
def test_a_head_the_base_already_holds_exports_the_trained_labels(tmp_path, labels):
    from transformers import AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    if not H.family_available("llama"):
        pytest.skip("llama unavailable")
    base, out = str(tmp_path / "base"), str(tmp_path / "out")
    config = H.make_spec("llama").config
    config.id2label, config.label2id = {0: "neg", 1: "pos"}, {"neg": 0, "pos": 1}
    torch.manual_seed(H.SEED)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, id2label=labels, label2id={v: k for k, v in labels.items()}, ignore_mismatched_sizes=True)
    model.config._name_or_path = base
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj"], task_type="SEQ_CLS"))
    H.seed_lora(peft_model)
    head = _distinct_head(len(labels), config.hidden_size)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if name.endswith("score.modules_to_save.default.weight"):
                param.copy_(head)

    H.run_merge(peft_model, base, out, save_dtype=torch.float32)

    data = _exported_config(out)
    assert data["id2label"] == {str(k): v for k, v in labels.items()}
    assert data["label2id"] == {v: k for k, v in labels.items()}
    reloaded = AutoModelForSequenceClassification.from_pretrained(out, local_files_only=True)
    assert torch.equal(reloaded.score.weight.detach().float(), head)


@pytest.mark.parametrize("head", ["score", "classifier", "classification_head"])
def test_every_trained_classifier_name_carries_its_labels(head):
    """BART and MBart name the head `classification_head`."""
    from unsloth_zoo.saving_utils import _has_trained_classifier

    model = torch.nn.Module()
    setattr(model, head, torch.nn.Module())
    getattr(model, head).modules_to_save = torch.nn.ModuleDict()
    assert _has_trained_classifier(model)


def test_the_backbone_merge_is_unchanged_by_the_seeding(tmp_path):
    base, out, _ = _build_seqcls_case(tmp_path)

    base_tensors = H.read_safetensors_dir(base)
    written = H.read_safetensors_dir(out)
    assert set(written) == set(base_tensors) | {"score.weight"}
    for key, tensor in base_tensors.items():
        if any(t in key for t in ("q_proj", "v_proj")):
            continue                                    # LoRA targets differ
        assert torch.equal(written[key], tensor), key


def test_a_half_precision_export_keeps_the_head(tmp_path):
    from transformers import AutoModelForSequenceClassification

    _, out, head = _build_seqcls_case(tmp_path, dtype=torch.bfloat16)
    written = H.read_safetensors_dir(out)
    assert written["score.weight"].dtype == torch.bfloat16
    reloaded = AutoModelForSequenceClassification.from_pretrained(out, local_files_only=True)
    got = reloaded.score.weight.detach().float()
    assert torch.allclose(got, head, atol=1e-2, rtol=1e-2)


def test_a_plain_causal_lm_export_is_untouched(tmp_path):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    if not H.family_available("llama"):
        pytest.skip("llama unavailable")
    base, out = str(tmp_path / "base"), str(tmp_path / "out")
    spec = H.make_spec("llama")
    torch.manual_seed(H.SEED)
    AutoModelForCausalLM.from_config(spec.config).to(torch.float32).save_pretrained(
        base, safe_serialization=True)
    model = AutoModelForCausalLM.from_pretrained(base)
    model.config._name_or_path = base
    peft_model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]))
    H.seed_lora(peft_model)
    H.run_merge(peft_model, base, out, save_dtype=torch.float32)

    assert set(H.read_safetensors_dir(out)) == set(H.read_safetensors_dir(base))
    data = _exported_config(out)
    assert data["architectures"] == ["LlamaForCausalLM"]
    assert "id2label" not in data or len(data["id2label"]) == 2   # transformers' own default


def test_only_modules_to_save_is_seeded_not_an_unbacked_lora():
    """Only modules_to_save weights exist nowhere else, so an unbacked LoRA target stays excluded."""
    import collections
    from unsloth_zoo.saving_utils import LoraStats, _unbacked_trained_tensors

    lora_weights = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    lora_weights["vision_tower.layers.0.q_proj"] = LoraStats(None, None, None, 0)
    assert _unbacked_trained_tensors(lora_weights, {"model.layers.0.q_proj.weight"},
                                     "LlamaForCausalLM") == {}


def test_a_backed_head_is_not_seeded_twice():
    import collections
    from unsloth_zoo.saving_utils import LoraStats, _unbacked_trained_tensors

    class _Saved(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.modules_to_save = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 3)})

    stats = LoraStats(None, None, None, 0)
    stats.module = _Saved()
    lora_weights = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    lora_weights["score"] = stats
    assert _unbacked_trained_tensors(lora_weights, {"score.weight"}, "LlamaForCausalLM") == {}
    assert "score.weight" in _unbacked_trained_tensors(
        lora_weights, {"model.embed_tokens.weight"}, "LlamaForCausalLM")


@pytest.mark.parametrize("name", ["lm_head", "embed_tokens", "model.language_model.lm_head"])
def test_backbone_tensors_are_never_seeded(name):
    """Seeding an lm_head for tied gemma3 broke text_only resize on transformers 4.51.3."""
    import collections
    from unsloth_zoo.saving_utils import LoraStats, _unbacked_trained_tensors

    class _Saved(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.modules_to_save = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 3)})

    stats = LoraStats(None, None, None, 0)
    stats.module = _Saved()
    lora_weights = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    lora_weights[name] = stats
    assert _unbacked_trained_tensors(lora_weights, {"model.layers.0.q_proj.weight"},
                                     "LlamaForCausalLM") == {}


def test_a_sharded_export_records_the_head_in_its_index(tmp_path):
    """transformers finds sharded keys only through weight_map."""
    from unsloth_zoo.saving_utils import _add_keys_to_index

    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({
        "metadata": {"total_size": 8},
        "weight_map": {"model.embed_tokens.weight": "model-00001-of-00002.safetensors"},
    }), encoding="utf-8")

    seeded = {"score.weight": "model-00002-of-00002.safetensors"}
    assert _add_keys_to_index(str(tmp_path), seeded) is True
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    assert weight_map["score.weight"] == "model-00002-of-00002.safetensors"
    assert weight_map["model.embed_tokens.weight"] == "model-00001-of-00002.safetensors"

    assert _add_keys_to_index(str(tmp_path), seeded) is False


def test_an_unsharded_export_has_no_index_to_touch(tmp_path):
    from unsloth_zoo.saving_utils import _add_keys_to_index
    assert _add_keys_to_index(str(tmp_path), {"score.weight": "model.safetensors"}) is False


def test_seeding_refuses_rather_than_dropping_the_head_when_disk_is_short(tmp_path, monkeypatch):
    """Appending moves every offset, so there is no in-place fallback."""
    import collections
    import shutil as _shutil
    from safetensors.torch import save_file
    from unsloth_zoo.saving_utils import LoraStats, _seed_unbacked_trained_tensors

    save_file({"model.embed_tokens.weight": torch.zeros(4, 4)},
              str(tmp_path / "model.safetensors"), metadata={"format": "pt"})

    class _Saved(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.modules_to_save = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 3)})

    stats = LoraStats(None, None, None, 0)
    stats.module = _Saved()
    lora_weights = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    lora_weights["score"] = stats

    monkeypatch.setattr(_shutil, "disk_usage",
                        lambda _p: type("U", (), {"free": 1024})())
    with pytest.raises(RuntimeError, match="not enough free disk"):
        _seed_unbacked_trained_tensors(str(tmp_path), ["model.safetensors"],
                                       lora_weights, "LlamaForCausalLM")
    assert set(H.read_safetensors_dir(str(tmp_path))) == {"model.embed_tokens.weight"}
    assert not list(tmp_path.glob("*.unsloth_seed_tmp"))


def test_the_corrected_config_is_re_uploaded_when_pushing():
    """The low-disk push skips Step 7, so the seeding block must re-upload config.json."""
    import inspect
    from unsloth_zoo.saving_utils import merge_and_overwrite_lora

    src = inspect.getsource(merge_and_overwrite_lora)
    seeded = src.split("_seeded_head_keys", 1)[1]
    block = seeded.split("for filename in ProgressBar", 1)[0]
    assert 'upload_items("config.json")' in block, (
        "the seeding block no longer re-uploads config.json; a low-disk push would leave "
        "the remote config describing the base architecture instead of the trained head."
    )


def test_the_mxfp4_rewrite_counts_a_seeded_head(tmp_path):
    """A seeded head has no lora_A but the mxfp4 merge must still count it."""
    import collections
    from safetensors.torch import save_file
    from unsloth_zoo.saving_utils import LoraStats, _merge_and_overwrite_lora_mxfp4

    head = torch.full((3, 4), 0.5)

    class _Saved(torch.nn.Module):
        def __init__(self):
            super().__init__()
            linear = torch.nn.Linear(4, 3, bias=False)
            with torch.no_grad():
                linear.weight.copy_(head)
            self.modules_to_save = torch.nn.ModuleDict({"default": linear})

    stats = LoraStats(None, None, None, 0)
    stats.module = _Saved()
    lora_weights = collections.defaultdict(lambda: None)
    lora_weights["score"] = stats

    fname = "model.safetensors"
    save_file({"score.weight": torch.zeros(3, 4, dtype=torch.bfloat16)},
              str(tmp_path / fname), metadata={"format": "pt"})

    count, keys = _merge_and_overwrite_lora_mxfp4(
        save_directory=str(tmp_path), filename=fname, lora_weights=lora_weights,
        output_dtype=torch.bfloat16, model_class_name="LlamaForSequenceClassification",
    )
    assert count == 1, (
        f"the mxfp4 rewrite counted {count} saved modules for one modules_to_save head; "
        "Step-7 would see one more backed module than saved and abort the export"
    )
    written = H.read_safetensors_dir(str(tmp_path))["score.weight"]
    assert torch.equal(written.float(), head), "the trained head was not written"


def test_appending_to_a_shard_leaves_the_existing_tensors_byte_identical(tmp_path):
    from safetensors.torch import save_file
    from unsloth_zoo.saving_utils import _stream_rewrite_resized_shard

    src = str(tmp_path / "model.safetensors")
    original = {"a": torch.randn(4, 5), "b": torch.arange(6, dtype=torch.float32)}
    save_file(original, src, metadata={"format": "pt"})

    with open(src, "rb") as f:
        length_of_header = int.from_bytes(f.read(8), "little")
        header_metadata = json.loads(f.read(length_of_header))

    added = {"score.weight": torch.full((3, 5), 0.25)}
    dst = str(tmp_path / "out.safetensors")
    _stream_rewrite_resized_shard(src, dst, header_metadata, length_of_header, added)

    from safetensors.torch import load_file
    got = load_file(dst)
    assert set(got) == {"a", "b", "score.weight"}
    for key, tensor in original.items():
        assert torch.equal(got[key], tensor), key
    assert torch.equal(got["score.weight"], added["score.weight"])


def _composite_head_config(family):
    import transformers

    extra = {"embedding_size": 32} if family == "Electra" else {}
    return getattr(transformers, family + "Config")(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, pad_token_id=1, **extra)


@pytest.mark.parametrize("base_class", [
    "RobertaForMaskedLM",
    "RobertaForSequenceClassification",
    "ElectraForSequenceClassification",
])
def test_a_head_of_several_layers_survives_the_merge(tmp_path, base_class):
    """RoBERTa and Electra heads hold `dense` and `out_proj`."""
    import transformers
    from transformers import AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    family = base_class.split("For")[0]
    base, out = str(tmp_path / "base"), str(tmp_path / "out")
    torch.manual_seed(H.SEED)
    getattr(transformers, base_class)(_composite_head_config(family)).save_pretrained(base)
    model = getattr(transformers, family + "ForSequenceClassification").from_pretrained(base)
    model.config._name_or_path = base
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules=["query"], task_type="SEQ_CLS"))
    H.seed_lora(peft_model)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "classifier.modules_to_save" in name:
                param.add_(0.5)
    peft_model.eval()
    ids = torch.tensor([[5, 3, 7]])
    with torch.no_grad():
        want = peft_model(ids).logits

    H.run_merge(peft_model, base, out, save_dtype=torch.float32)

    reloaded, info = AutoModelForSequenceClassification.from_pretrained(
        out, output_loading_info=True, local_files_only=True)
    assert [k for k in info["missing_keys"] if "classifier" in k] == []
    trained = peft_model.base_model.model.classifier.modules_to_save["default"].state_dict()
    for key, tensor in trained.items():
        assert torch.equal(reloaded.classifier.state_dict()[key], tensor), key
    with torch.no_grad():
        assert torch.allclose(reloaded.eval()(ids).logits, want, atol=1e-5)


def test_a_head_holding_a_raw_parameter_is_still_refused():
    from transformers import RobertaForSequenceClassification
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.saving_utils import create_lora_statistics

    model = RobertaForSequenceClassification(_composite_head_config("Roberta"))
    model.classifier.scale = torch.nn.Parameter(torch.ones(1))
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules=["query"], task_type="SEQ_CLS"))
    with pytest.raises(RuntimeError, match="do not match"):
        create_lora_statistics(peft_model)


@pytest.mark.parametrize("labels", [
    {0: "spam", 1: "ham"},
    {0: "spam", 1: "ham", 2: "other"},
], ids=["relabelled", "resized"])
@pytest.mark.parametrize("family, head, target", [
    ("Roberta", "classifier", "query"),
    ("Bart", "classification_head", "q_proj"),
])
def test_a_composite_head_the_base_holds_exports_the_trained_labels(tmp_path, family, head, target, labels):
    import transformers
    from transformers import AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    base, out = str(tmp_path / "base"), str(tmp_path / "out")
    if family == "Bart":
        config = transformers.BartConfig(
            vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1, encoder_ffn_dim=64,
            decoder_ffn_dim=64, encoder_attention_heads=4, decoder_attention_heads=4)
    else:
        config = _composite_head_config(family)
    config.id2label, config.label2id = {0: "neg", 1: "pos"}, {"neg": 0, "pos": 1}
    torch.manual_seed(H.SEED)
    getattr(transformers, family + "ForSequenceClassification")(config).save_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, id2label=labels, label2id={v: k for k, v in labels.items()}, ignore_mismatched_sizes=True)
    model.config._name_or_path = base
    peft_model = get_peft_model(model, LoraConfig(
        r=4, target_modules=[target], modules_to_save=[head], task_type="SEQ_CLS"))
    H.seed_lora(peft_model)

    H.run_merge(peft_model, base, out, save_dtype=torch.float32)

    data = _exported_config(out)
    assert data["id2label"] == {str(k): v for k, v in labels.items()}
    assert data["label2id"] == {v: k for k, v in labels.items()}
    reloaded = AutoModelForSequenceClassification.from_pretrained(out, local_files_only=True)
    trained = getattr(peft_model.base_model.model, head).modules_to_save["default"].state_dict()
    for key, tensor in trained.items():
        assert torch.equal(getattr(reloaded, head).state_dict()[key], tensor), key


def test_a_composite_head_part_can_be_held_resident_for_block_swap():
    """The dequantizing exporter walks `x.module.parameters()` via swapped_weights_resident."""
    from transformers import RobertaForSequenceClassification
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.block_swap import swapped_weights_resident
    from unsloth_zoo.saving_utils import create_lora_statistics

    model = RobertaForSequenceClassification(_composite_head_config("Roberta"))
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules=["query"], task_type="SEQ_CLS"))
    lora_weights, _ = create_lora_statistics(peft_model)
    for key in ("classifier.dense", "classifier.out_proj"):
        with swapped_weights_resident(lora_weights[key].module):
            pass
