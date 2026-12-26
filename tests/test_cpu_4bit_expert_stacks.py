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

"""MoE checkpoints stored in bitsandbytes 4-bit (the -bnb-4bit repos) on the CPU: gpt-oss with one Linear per expert,
Qwen3-MoE with one tensor per expert, and stored stacks. Each loads, trains, generates and saves, with its experts in
4-bit in RAM."""

import json
import os
import subprocess
import sys

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")
import transformers
from safetensors.torch import load_file, save_file

from unsloth_zoo.cpu import FastCPUModel

# conftest imports unsloth with its GPU patches, which `import unsloth` on a CPU leaves out: they load 4-bit experts too.
_PLAIN = os.environ.get("UNSLOTH_TEST_PLAIN_CPU_PROCESS") == "1"
_plain = pytest.mark.skipif(not _PLAIN, reason = "runs in the process that test_in_a_plain_cpu_process starts")


@pytest.mark.skipif(_PLAIN, reason = "is that process")
def test_in_a_plain_cpu_process():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "UNSLOTH_TEST_PLAIN_CPU_PROCESS": "1", "UNSLOTH_IS_PRESENT": "1", "CUDA_VISIBLE_DEVICES": "",
           "PYTHONPATH": os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH"))))}
    run = subprocess.run([sys.executable, "-m", "pytest", "--noconftest", "-q", "-rfEs", "--tb=short", "-p", "no:logging",
                          "--show-capture=no", os.path.abspath(__file__)], env = env, cwd = root, text = True,
                         stdout = subprocess.PIPE, stderr = subprocess.STDOUT)
    print(run.stdout[-8000:])
    assert run.returncode == 0, run.stdout[-8000:]
    assert " passed" in run.stdout


_COMMON = dict(vocab_size = 128, hidden_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
               num_key_value_heads = 2, max_position_embeddings = 64, tie_word_embeddings = False, pad_token_id = 0)
_QUANT = dict(quant_method = "bitsandbytes", load_in_4bit = True, load_in_8bit = False, bnb_4bit_quant_type = "nf4",
              bnb_4bit_use_double_quant = True, bnb_4bit_compute_dtype = "float32", bnb_4bit_quant_storage = "uint8",
              llm_int8_skip_modules = ["lm_head", "router", "embed_tokens"], llm_int8_threshold = 6.0,
              llm_int8_enable_fp32_cpu_offload = False, llm_int8_has_fp16_weight = False)
_ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_V5 = int(transformers.__version__.split(".")[0]) >= 5
IDS = torch.tensor([[5, 9, 33, 70, 2, 101, 64, 8, 19, 77, 45, 6]])


class _Tokenizer:
    pad_token = eos_token = "</s>"
    pad_token_id = eos_token_id = 2
    padding_side = "right"

    def __init__(self):
        self.init_kwargs = {}

    def __len__(self):
        return 128

    def save_pretrained(self, *args, **kwargs):
        return ()


@pytest.fixture(autouse = True)
def _cpu_4bit(monkeypatch):
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.runtime import patch_bnb_cpu_dequant_4bit
    patch_bnb_cpu_dequant_4bit()  # bitsandbytes <= 0.50.2 decodes rows of 32 wrong, also in the reference below
    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    try:
        import peft.tuners.lora.torchao as peft_torchao
        monkeypatch.setattr(peft_torchao, "is_torchao_available", lambda: False)  # an old PEFT cannot import a new torchao
    except (ImportError, AttributeError):
        pass


def _config(layout):
    if layout == "gpt_oss":
        return transformers.GptOssConfig(**_COMMON, intermediate_size = 64, num_local_experts = 4,
                                         num_experts_per_tok = 2, head_dim = 32, sliding_window = 16,
                                         layer_types = ["sliding_attention", "full_attention"])
    if layout == "stack" and not _V5:
        pytest.skip("transformers 4 has one module per expert")
    return transformers.Qwen3MoeConfig(**_COMMON, intermediate_size = 64, moe_intermediate_size = 32, num_experts = 4,
                                       num_experts_per_tok = 2, head_dim = 16)


def _write(layout, folder):
    """A checkpoint in the layout of unsloth/gpt-oss-20b-unsloth-bnb-4bit (gpt_oss), unsloth/Qwen3-30B-A3B-bnb-4bit
    (per_expert) or unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit (stack), and beside it a 16-bit model with the decoded weights."""
    torch.manual_seed(0)
    config = _config(layout)
    model = transformers.AutoModelForCausalLM.from_config(config).to(torch.bfloat16).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std = 0.05)
    dense, packed = str(folder / "dense"), str(folder / "packed")
    model.save_pretrained(dense)
    source, out = load_file(dense + "/model.safetensors"), {}

    def quantize(name, weight):
        data, state = bnb.functional.quantize_4bit(weight.float().contiguous(), blocksize = 64, quant_type = "nf4",
                                                   compress_statistics = True)
        out[name] = data.contiguous().clone()
        for key, value in state.as_dict(packed = True).items():
            out[f"{name}.{key}"] = value.contiguous().clone()
        return bnb.functional.dequantize_4bit(data, state).reshape(weight.shape).contiguous()

    stacks = dict(model.named_parameters()) if layout == "stack" else {}
    for name, value in list(source.items()):
        expert = ".experts." in name
        if layout == "gpt_oss" and expert:
            if name.endswith("_bias"):
                continue
            decoded = []
            for e in range(value.shape[0]):
                one = f"{name}s.{e}"
                decoded.append(quantize(one + ".weight", value[e].t()).t())
                out[one + ".bias"] = source[name + "_bias"][e].half().clone()
            source[name] = torch.stack(decoded).contiguous()
        elif layout == "gpt_oss" and ".router." in name:
            out[name.replace(".router.", ".router.linear.")] = value.half()
        elif layout == "stack" and expert:
            continue
        elif name.endswith("_proj.weight") or layout == "per_expert" and name.endswith(".mlp.gate.weight"):
            source[name] = quantize(name, value)
        else:
            out[name] = value
    for name, value in stacks.items():
        if ".experts." in name:
            decoded = quantize(name, value)
            inner = value.shape[1] // 2
            for e in range(value.shape[0]):
                key = f"{name.rpartition('.')[0]}.{e}."
                if name.endswith("gate_up_proj"):
                    source[key + "gate_proj.weight"] = decoded[e, :inner].clone()
                    source[key + "up_proj.weight"] = decoded[e, inner:].clone()
                else:
                    source[key + "down_proj.weight"] = decoded[e].clone()
    save_file({k: v.float() for k, v in source.items()}, dense + "/model.safetensors", metadata = {"format": "pt"})
    with open(dense + "/config.json") as f:
        fields = json.load(f)
    # The dtype it is stored in: a CPU without bfloat16 matmuls would round a bfloat16 checkpoint's frozen weights.
    fields.update({k: "float32" for k in ("dtype", "torch_dtype") if k in fields})
    with open(dense + "/config.json", "w") as f:
        json.dump(fields, f)
    config.save_pretrained(packed)
    save_file(out, packed + "/model.safetensors", metadata = {"format": "pt"})
    with open(packed + "/config.json") as f:
        fields = json.load(f)
    fields.update(quantization_config = _QUANT, architectures = [type(model).__name__])
    with open(packed + "/config.json", "w") as f:
        json.dump(fields, f)
    return packed, dense


@pytest.fixture(params = ["gpt_oss", "per_expert", "stack"])
def layout(request):
    return request.param


@pytest.fixture
def checkpoint(layout, tmp_path):
    return _write(layout, tmp_path)


def _load(path, **kwargs):
    loaded = FastCPUModel.from_pretrained(path, max_seq_length = 32, dtype = torch.float32,
                                          **{"load_in_4bit": True, **kwargs})
    return loaded[0] if isinstance(loaded, tuple) else loaded


def _peft(model, **kwargs):
    return FastCPUModel.get_peft_model(model, **{"r": 4, "lora_alpha": 8, "target_modules": list(_ALL),
                                                 "use_gradient_checkpointing": False, **kwargs})


def _logits(model):
    model.eval()
    with torch.no_grad():
        return model(input_ids = IDS).logits.float()


def _expert_bytes(model):
    return sum(p.numel() * p.element_size() for n, p in model.named_parameters()
               if ".experts." in n and ".lora_" not in n and p.dim() == 2)


def _randomize(model, std = 0.02):
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_" in name:
                p.normal_(std = std)


@_plain
def test_loads_in_4bit_and_matches_the_decoded_weights(checkpoint, layout):
    packed, dense = checkpoint
    model, want = _load(packed), _load(dense, load_in_4bit = False)
    assert model.is_loaded_in_4bit
    # Two layers, 4 experts, 3 matrices of 64 x inner, half a byte each.
    assert _expert_bytes(model) == 2 * 4 * 3 * 64 * (64 if layout == "gpt_oss" else 32) // 2
    torch.testing.assert_close(_logits(model), _logits(want), atol = 1e-5, rtol = 0)


@_plain
@pytest.mark.parametrize("checkpointing", [False, "unsloth"])
def test_lora_on_the_experts_matches_16bit_training(checkpoint, layout, checkpointing):
    packed, dense = checkpoint
    models = [_peft(_load(packed), use_gradient_checkpointing = checkpointing),
              _peft(_load(dense, load_in_4bit = False), use_gradient_checkpointing = checkpointing)]
    names = {n for n, p in models[0].named_parameters() if p.requires_grad and ".experts." in n}
    assert names
    if layout == "gpt_oss":
        assert any(n.endswith("gate_up_projs.3.lora_A.default.weight") for n in names)
        # 16-bit gpt-oss has one LoRA per stack: compare the steps with attention LoRA only, below.
    losses = []
    for model in models:
        if layout != "gpt_oss" or model is models[0]:
            _randomize(model)
        model.train()
        losses.append(model(input_ids = IDS, labels = IDS).loss)
        losses[-1].backward()
    grads = [{n: p.grad for n, p in m.named_parameters() if p.requires_grad} for m in models]
    # A gpt-oss expert that no token was routed to has no gradient.
    assert all(g is not None or layout == "gpt_oss" and ".experts." in n for n, g in grads[0].items())
    assert sum(float(g.abs().sum()) for n, g in grads[0].items() if g is not None and ".experts." in n) > 0
    if layout != "gpt_oss":
        assert torch.allclose(losses[0], losses[1], atol = 1e-5)
        assert grads[0].keys() == grads[1].keys()
        for name, grad in grads[0].items():
            assert torch.allclose(grad, grads[1][name], atol = 1e-5), name


@_plain
def test_default_targets_reach_the_experts(checkpoint, layout):
    def trained(**kwargs):
        model = FastCPUModel.get_peft_model(_load(checkpoint[0]), r = 4, lora_alpha = 8,
                                            use_gradient_checkpointing = False, **kwargs)
        return {n for n, p in model.named_parameters() if p.requires_grad}

    default = trained()
    assert any(".experts." in n for n in default)
    assert default == trained(target_modules = list(_ALL))
    assert not any(".experts." in n for n in trained(finetune_mlp_modules = False))
    one_layer = trained(layers_to_transform = [1])
    assert any(".experts." in n for n in one_layer) and not any(".layers.0." in n for n in one_layer)


@_plain
def test_gpt_oss_expert_gradients_match_the_dense_layer(tmp_path):
    packed, dense = _write("gpt_oss", tmp_path)
    ours = _load(packed).model.layers[0].mlp
    want = _load(dense, load_in_4bit = False).model.layers[0].mlp
    x = torch.randn(1, 24, 64)
    results = []
    for mlp in (ours, want):
        rows = x.clone().requires_grad_()
        out = mlp(rows)[0]
        out.square().sum().backward()
        results.append((out.detach(), rows.grad))
    assert torch.allclose(results[0][0], results[1][0], atol = 1e-5)
    assert torch.allclose(results[0][1], results[1][1], atol = 1e-4)


@_plain
def test_training_lowers_the_loss_and_the_adapter_reloads(checkpoint, tmp_path):
    from peft import PeftModel
    packed, _ = checkpoint
    model = _peft(_load(packed))
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-1)
    losses = []
    for _ in range(12):
        loss = model(input_ids = IDS, labels = IDS).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.02
    want = _logits(model)
    model.save_pretrained(str(tmp_path / "adapter"))
    saved = load_file(str(tmp_path / "adapter" / "adapter_model.safetensors"))
    assert any(".experts." in key for key in saved)
    again = PeftModel.from_pretrained(_load(packed), str(tmp_path / "adapter"))
    assert torch.allclose(_logits(again), want, atol = 1e-5)
    with again.disable_adapter():
        base = _logits(again)
    assert torch.allclose(base, _logits(_load(packed)), atol = 1e-5) and not torch.allclose(base, want, atol = 1e-3)


@_plain
def test_a_16bit_model_reloads_its_expert_adapter(tmp_path):
    from peft import PeftModel
    _, dense = _write("per_expert", tmp_path)
    model = _peft(_load(dense, load_in_4bit = False), target_modules = ["gate_proj", "up_proj", "down_proj"])
    _randomize(model, std = 0.2)
    want = _logits(model)
    model.save_pretrained(str(tmp_path / "adapter"))
    base = _load(dense, load_in_4bit = False)
    assert not torch.allclose(_logits(base), want, atol = 1e-3)
    assert torch.allclose(_logits(PeftModel.from_pretrained(base, str(tmp_path / "adapter"))), want, atol = 1e-5)


@_plain
def test_a_bf16_gguf_export_takes_experts_of_which_some_hold_only_bf16_values(tmp_path, monkeypatch):
    """Training the biases moves only the experts that got tokens: the others keep the checkpoint's bfloat16 values."""
    from unsloth_zoo.cpu import loader
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    packed, _ = _write("gpt_oss", tmp_path)
    model = _peft(_load(packed))
    _randomize(model)
    biases = [p for n, p in model.named_parameters() if ".experts." in n and n.endswith(".bias")]
    assert len(biases) == 16
    for i, bias in enumerate(biases):
        bias.data.fill_(0.5 if i % 4 == 0 else 0.1)
    for name, grid in (("plain", None), ("grid", torch.bfloat16)):
        loader._save_merged(model, str(tmp_path / name), "merged_float32", grid = grid)
    plain, grid = (load_file(tmp_path / name / "model.safetensors") for name in ("plain", "grid"))
    assert set(plain) == set(grid)
    stacks = [name for name in plain if name.endswith("proj_bias")]
    assert len(stacks) == 4
    for name in stacks:
        assert grid[name].dtype == torch.float32 and torch.equal(grid[name], plain[name]), name


@_plain
def test_decodes_straight_to_the_dtype_of_the_model(checkpoint, monkeypatch):
    """The checkpoints here decode to float32, as an older one might; the cast after every decode takes about 20 times as long as the decode."""
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: True)  # else a CPU without it computes in float32
    loaded = FastCPUModel.from_pretrained(checkpoint[0], max_seq_length = 32, dtype = torch.bfloat16, load_in_4bit = True)
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    states = {s.dtype for p in model.parameters() if type(p).__name__ == "Params4bit"
              for s in (p.quant_state, *(s for row in getattr(p, "_unsloth_expert_states", ()) for s in row))}
    assert states == {torch.bfloat16} and torch.isfinite(_logits(model)).all()


@_plain
def test_generates(checkpoint):
    packed, dense = checkpoint
    out = [_load(p, load_in_4bit = p == packed).generate(IDS, attention_mask = torch.ones_like(IDS), max_new_tokens = 8,
                                                         do_sample = False, eos_token_id = None)
           for p in checkpoint]
    assert torch.equal(*out) and out[0].shape[1] == IDS.shape[1] + 8


@_plain
def test_merged_save_reloads_in_16bit(checkpoint, layout, tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    packed, dense = checkpoint
    model = _peft(_load(packed))
    _randomize(model)
    want = _logits(model)
    model.save_pretrained_merged(str(tmp_path / "merged"), _Tokenizer(), dtype = torch.float32)
    saved = load_file(str(tmp_path / "merged" / "model.safetensors"))
    if layout != "stack":  # the stored names: a stack stays one
        assert {k: tuple(v.shape) for k, v in saved.items()} == \
            {k: tuple(v.shape) for k, v in load_file(dense + "/model.safetensors").items()}
    assert not any(v.dtype == torch.uint8 for v in saved.values())
    merged = _load(str(tmp_path / "merged"), load_in_4bit = False)
    assert torch.allclose(_logits(merged), want, atol = 1e-4)


@_plain
def test_a_merged_gpt_oss_kept_in_4bit_is_saved_dense(tmp_path, monkeypatch):
    packed, dense = _write("gpt_oss", tmp_path)
    model = _peft(_load(packed), target_modules = ["q_proj", "v_proj"])
    _randomize(model)
    model = model.merge_and_unload()
    want = _logits(model)
    monkeypatch.setenv("UNSLOTH_CPU_STREAM_MERGE", "0")
    with pytest.raises(NotImplementedError, match = "Nothing was written"):  # it would write one tensor per expert
        model.save_pretrained_merged(str(tmp_path / "copied"), _Tokenizer())
    assert not (tmp_path / "copied").exists()
    monkeypatch.setenv("UNSLOTH_CPU_STREAM_MERGE", "1")
    model.save_pretrained_merged(str(tmp_path / "merged"), _Tokenizer(), dtype = torch.float32)
    assert load_file(str(tmp_path / "merged" / "model.safetensors")).keys() == load_file(dense + "/model.safetensors").keys()
    assert torch.allclose(_logits(_load(str(tmp_path / "merged"), load_in_4bit = False)), want, atol = 1e-4)


@_plain
def test_dense_4bit_checkpoint_merges(tmp_path, monkeypatch):
    """No experts at all: transformers 5 keeps bitsandbytes' load operation as a conversion to reverse at the save, and it
    has no reverse, so the merged save of every -bnb-4bit repo was refused."""
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    config = transformers.LlamaConfig(**_COMMON, intermediate_size = 64)
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(config).save_pretrained(str(tmp_path / "packed"))
    path, out = str(tmp_path / "packed" / "model.safetensors"), {}
    for name, value in load_file(path).items():
        if not name.endswith("_proj.weight"):
            out[name] = value
            continue
        data, state = bnb.functional.quantize_4bit(value.contiguous(), quant_type = "nf4", compress_statistics = True)
        out[name] = data.contiguous().clone()
        out.update({f"{name}.{k}": v.contiguous().clone() for k, v in state.as_dict(packed = True).items()})
    save_file(out, path, metadata = {"format": "pt"})
    with open(str(tmp_path / "packed" / "config.json")) as f:
        fields = json.load(f)
    with open(str(tmp_path / "packed" / "config.json"), "w") as f:
        json.dump({**fields, "quantization_config": _QUANT}, f)
    model = _peft(_load(str(tmp_path / "packed")))
    _randomize(model)
    want = _logits(model)
    model.save_pretrained_merged(str(tmp_path / "merged"), _Tokenizer(), dtype = torch.float32)
    torch.testing.assert_close(_logits(_load(str(tmp_path / "merged"), load_in_4bit = False)), want, atol = 1e-4, rtol = 0)


@_plain
def test_one_expert_decodes_as_in_the_stack():
    from unsloth_zoo.cpu.bnb_experts import decode_expert
    torch.manual_seed(0)
    # 96 x 72 = 108 scales per expert: experts start inside a block of 256 second-level scales.
    weight = torch.randn(7, 96, 72) * torch.logspace(-2, 1, 7)[:, None, None]
    param = bnb.nn.Params4bit(weight, requires_grad = False, quant_type = "nf4", compress_statistics = True).to("cpu")
    param._original_shape = weight.shape
    whole = bnb.functional.dequantize_4bit(param.data, param.quant_state).reshape(weight.shape)
    assert getattr(param.quant_state, "nested", False)
    for e in range(7):
        assert torch.equal(decode_expert(param, e), whole[e])

