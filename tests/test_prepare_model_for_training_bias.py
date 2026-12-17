"""Regression tests: PEFT's bias choice must survive prepare_model_for_training; CPU-only tiny Llama."""
import os
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM


def _tiny_llama(dtype=torch.float32, with_bias=True):
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        attention_bias=with_bias,
        mlp_bias=with_bias,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg)
    if dtype != torch.float32:
        model = model.to(dtype)
    model.config.torch_dtype = dtype
    return model


def _bias_names(model):
    return [n for n, _ in model.named_parameters() if n.endswith(".bias")]


def _lora(model, bias):
    from peft import LoraConfig, get_peft_model

    return get_peft_model(
        model,
        LoraConfig(
            r=8, lora_alpha=8, bias=bias,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        ),
    )


def _trainable_bias_count(model):
    return sum(
        p.requires_grad for n, p in model.named_parameters() if n.endswith(".bias"))


def test_peft_bias_all_stays_trainable():
    """bias='all': every bias PEFT enabled stays trainable after prepare."""
    pytest.importorskip("peft")
    from unsloth_zoo.training_utils import prepare_model_for_training

    model = _lora(_tiny_llama(), bias="all")
    before = _trainable_bias_count(model)
    assert before > 0, "PEFT should enable biases for bias='all'"

    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False,
        full_finetuning=False,
    )
    after = _trainable_bias_count(model)
    assert after == before, f"bias='all' lost trainable biases: {before} -> {after}"
    params = dict(model.named_parameters())
    base_w = next(n for n in params
                  if n.endswith("q_proj.base_layer.weight"))
    assert not params[base_w].requires_grad


def test_peft_bias_none_stays_frozen():
    """bias='none' (default): no biases trainable before or after -> unchanged."""
    pytest.importorskip("peft")
    from unsloth_zoo.training_utils import prepare_model_for_training

    model = _lora(_tiny_llama(), bias="none")
    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False,
        full_finetuning=False,
    )
    assert _trainable_bias_count(model) == 0


def test_peft_trainable_bias_keeps_module_dtype():
    """A trainable bias keeps its Linear's bf16 dtype; fp32 would mismatch the matmul dtype."""
    pytest.importorskip("peft")
    from unsloth_zoo.training_utils import prepare_model_for_training

    model = _lora(_tiny_llama(dtype=torch.bfloat16), bias="all")
    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False,
        full_finetuning=False, float32_mixed_precision=True,
    )
    params = dict(model.named_parameters())
    bias_name = next(n for n in params
                     if n.endswith(".bias") and params[n].requires_grad)
    weight_name = bias_name[:-len("bias")] + "weight"
    assert params[bias_name].dtype == torch.bfloat16, params[bias_name].dtype
    assert params[bias_name].dtype == params[weight_name].dtype


def test_peft_bias_gradient_flows_after_backward():
    """With bias='all' on CPU, trainable biases get a finite grad after backward; frozen weights get none."""
    pytest.importorskip("peft")
    from unsloth_zoo.training_utils import prepare_model_for_training

    model = _lora(_tiny_llama(), bias="all")
    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False,
        full_finetuning=False,
    )

    input_ids = torch.randint(0, 64, (1, 8))
    # Compute loss from logits: labels= hits fused CUDA CE, which aborts on a CPU-only build.
    logits = model(input_ids=input_ids).logits.float()
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)), input_ids.view(-1))
    loss.backward()

    params = dict(model.named_parameters())
    a_bias = next(n for n in params
                  if n.endswith(".bias") and params[n].requires_grad)
    a_grad = params[a_bias].grad
    assert a_grad is not None, "trainable bias must receive a grad"
    assert torch.isfinite(a_grad).all(), "bias grad must be finite"
    assert a_grad.abs().sum() > 0, "bias grad must be non-zero (gradient flowed)"
    base_w = next(n for n in params if n.endswith("q_proj.base_layer.weight"))
    assert params[base_w].grad is None, "frozen base weight must not accumulate grad"


def test_non_peft_model_biases_stay_frozen():
    """Non-PEFT biases start requires_grad=True but stay frozen on the LoRA path; only PEFT keeps bias."""
    from unsloth_zoo.training_utils import prepare_model_for_training

    model = _tiny_llama()  # plain LlamaForCausalLM, no PEFT
    assert any(p.requires_grad for n, p in model.named_parameters()
               if n.endswith(".bias")), "fresh nn.Linear biases default to trainable"

    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False,
        full_finetuning=False,
    )
    assert _trainable_bias_count(model) == 0, \
        "non-PEFT biases must be frozen on the LoRA path"


def test_modules_to_save_bias_not_preserved_on_bias_none():
    """modules_to_save is trained as a whole, not via the PEFT bias branch."""
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.training_utils import prepare_model_for_training

    model = get_peft_model(
        _tiny_llama(),
        LoraConfig(
            r=8, lora_alpha=8, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            modules_to_save=["gate_proj"],
        ),
    )
    saved = [n for n, _ in model.named_parameters() if ".modules_to_save." in n]
    saved_bias = next(n for n in saved if n.endswith(".bias"))
    saved_weight = next(n for n in saved if n.endswith(".weight"))
    params = dict(model.named_parameters())
    assert params[saved_bias].requires_grad, "PEFT should mark the saved module trainable"

    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False,
        full_finetuning=False, patch_modules_to_save=False,
    )
    params = dict(model.named_parameters())
    assert _trainable_bias_count(model) == 0, "bias='none' must leave all biases frozen"
    assert params[saved_bias].requires_grad == params[saved_weight].requires_grad


@pytest.mark.parametrize("bias", ["all", "lora_only"])
def test_peft_trainable_bias_float16_gets_float32_master(bias):
    """float16: trainable biases get float32 masters so the GradScaler can unscale them."""
    pytest.importorskip("peft")
    from unsloth_zoo.training_utils import prepare_model_for_training

    torch.manual_seed(0)
    model = _lora(_tiny_llama(dtype=torch.float16), bias=bias)
    trainable_before = _trainable_bias_count(model)
    assert trainable_before > 0
    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False,
        full_finetuning=False,
    )
    assert _trainable_bias_count(model) == trainable_before
    params = dict(model.named_parameters())
    trainable = {n: p.dtype for n, p in params.items() if p.requires_grad}
    assert set(trainable.values()) == {torch.float32}, trainable
    base_w = next(n for n in params if n.endswith("q_proj.base_layer.weight"))
    assert params[base_w].dtype == torch.float16  # frozen base stays float16

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    # Small scale avoids a float16 overflow that would make GradScaler skip the step.
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0**8)
    input_ids = torch.randint(0, 64, (2, 8))
    with torch.autocast("cpu", dtype=torch.float16):
        logits = model(input_ids=input_ids).logits
    loss = torch.nn.functional.cross_entropy(
        logits.float().view(-1, logits.size(-1)), input_ids.view(-1))
    scaler.scale(loss).backward()
    biases = {n: p.detach().clone() for n, p in params.items()
              if n.endswith(".bias") and p.requires_grad}
    scaler.unscale_(opt)
    scaler.step(opt)
    scale = scaler.get_scale()
    scaler.update()
    assert scaler.get_scale() >= scale, "the scaled float16 backward overflowed, so GradScaler skipped the step"
    moved = [n for n, b in biases.items() if not torch.equal(b, params[n].detach())]
    assert moved, "no trainable bias was updated"


def _float16_bias_model(bias, save_base_to=None):
    from unsloth_zoo.training_utils import prepare_model_for_training

    torch.manual_seed(0)
    model = _tiny_llama(dtype=torch.float16)
    if save_base_to is not None:
        model.save_pretrained(save_base_to)
    model = _lora(model, bias=bias)
    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False,
        full_finetuning=False,
    )
    return model


def _trainable_biases(model):
    return {n: p for n, p in model.named_parameters() if n.endswith(".bias") and p.requires_grad}


@pytest.mark.parametrize("bias", ["all", "lora_only"])
def test_float16_bias_master_runs_without_autocast(bias):
    """eval / generate outside autocast: the float32 master is cast to float16 in forward."""
    pytest.importorskip("peft")
    model = _float16_bias_model(bias)
    masters = _trainable_biases(model)
    assert masters and {p.dtype for p in masters.values()} == {torch.float32}
    model.eval()
    input_ids = torch.randint(0, 64, (1, 5))
    with torch.no_grad():
        assert model(input_ids=input_ids).logits.dtype == torch.float16
    out = model.generate(input_ids=input_ids, max_new_tokens=3, do_sample=False)
    assert out.shape == (1, 8)
    after = _trainable_biases(model)
    assert after.keys() == masters.keys()
    assert all(after[n] is masters[n] for n in masters)
    assert all(isinstance(p, torch.nn.Parameter) and p.dtype == torch.float32 for p in after.values())


def test_float16_bias_master_trains_without_autocast():
    """A no-autocast float16 step: the bias gradient lands on the float32 master, so the GradScaler unscales it."""
    pytest.importorskip("peft")
    model = _float16_bias_model("all")
    params = _trainable_biases(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    scaler = torch.amp.GradScaler("cpu")
    input_ids = torch.randint(0, 64, (2, 8))
    logits = model(input_ids=input_ids).logits
    loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), input_ids.view(-1))
    scaler.scale(loss).backward()
    before = {n: p.detach().clone() for n, p in params.items()}
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in params.values())
    scaler.unscale_(opt)
    scaler.step(opt)
    scaler.update()
    assert any(not torch.equal(before[n], p.detach()) for n, p in params.items())


def test_float16_bias_master_compiles():
    """The cast hook traces in one graph and matches eager."""
    pytest.importorskip("peft")
    from torch._dynamo.testing import CompileCounter

    model = _float16_bias_model("all")
    q_proj = model.base_model.model.model.layers[0].self_attn.q_proj
    x = torch.randn(2, 3, 16, dtype=torch.float16)
    torch._dynamo.reset()
    counter = CompileCounter()
    try:
        out = torch.compile(q_proj, backend=counter, fullgraph=True)(x)
    finally:
        torch._dynamo.reset()
    assert counter.frame_count == 1
    assert out.dtype == torch.float16
    torch.testing.assert_close(out, q_proj(x))
    out.float().sum().backward()
    assert q_proj.base_layer.bias.grad.dtype == torch.float32


def test_float16_bias_master_merges_in_the_model_dtype(tmp_path):
    """Merged exports write the trained bias in the float16 save dtype, and PEFT's merge still runs."""
    pytest.importorskip("peft")
    from safetensors import safe_open
    import _merge_e2e_helpers as H

    H.set_offline_cpu_env()
    base = str(tmp_path / "base")
    model = _float16_bias_model("all", save_base_to=base)
    params = _trainable_biases(model)
    with torch.no_grad():
        for p in params.values():
            p.add_(0.25)
    out = str(tmp_path / "out")
    H.run_merge(model, base, out, save_dtype=torch.float16)
    name = next(n for n in params if n.endswith("q_proj.base_layer.bias"))
    key = name.replace("base_model.model.", "", 1).replace(".base_layer", "")
    files = [f for f in os.listdir(out) if f.endswith(".safetensors")]
    found = None
    for f in files:
        with safe_open(os.path.join(out, f), "pt") as handle:
            if key in handle.keys():
                found = handle.get_tensor(key)
    assert found is not None, key
    assert found.dtype == torch.float16
    torch.testing.assert_close(found, params[name].detach().to(torch.float16))

    merged = model.merge_and_unload()
    with torch.no_grad():
        assert merged(input_ids=torch.randint(0, 64, (1, 4))).logits.dtype == torch.float16


@pytest.mark.parametrize("bias", ["all", "lora_only"])
@pytest.mark.parametrize("target", [torch.float32, torch.bfloat16])
def test_float16_bias_master_follows_a_later_model_cast(bias, target):
    """model.float() / model.bfloat16() after prepare: the cast follows the current dtype."""
    pytest.importorskip("peft")
    model = _float16_bias_model(bias).to(target)
    with torch.no_grad():
        assert model(input_ids=torch.randint(0, 64, (1, 5))).logits.dtype == target
    assert all(p.dtype == target for p in _trainable_biases(model).values())


@pytest.mark.parametrize("target", [torch.float32, torch.bfloat16])
def test_float16_bias_master_merged_then_cast(target):
    """The hooks survive merge_and_unload: a merged model cast to float32 / bfloat16 still runs a plain forward."""
    pytest.importorskip("peft")
    merged = _float16_bias_model("all").merge_and_unload().to(target)
    with torch.no_grad():
        assert merged(input_ids=torch.randint(0, 64, (1, 4))).logits.dtype == target


def test_float16_bias_master_runs_under_accelerate_cpu_offload():
    """Accelerate offload materializes params after pre-hooks: the cast must still apply."""
    pytest.importorskip("peft")
    accelerate = pytest.importorskip("accelerate")
    model = _float16_bias_model("all").eval()
    input_ids = torch.randint(0, 64, (1, 5))
    with torch.no_grad():
        expected = model(input_ids=input_ids).logits
    accelerate.cpu_offload(model, execution_device=torch.device("cpu"))
    with torch.no_grad():
        out = model(input_ids=input_ids).logits
    assert out.dtype == torch.float16
    torch.testing.assert_close(out, expected)


def _replicate_on_cpu(module):
    """torch.nn.parallel.replicate without CUDA keeps the cast on replicas."""
    replica = module._replicate_for_data_parallel()
    replica._former_parameters = {}
    for key, child in module._modules.items():
        setattr(replica, key, None if child is None else _replicate_on_cpu(child))
    for key, param in module._parameters.items():
        if param is None:
            replica._parameters[key] = None
        else:
            copy = param.view_as(param)
            setattr(replica, key, copy)
            replica._former_parameters[key] = copy
    return replica


def test_float16_bias_master_runs_on_data_parallel_replicas():
    """DataParallel replicas hold the bias as a plain attribute and still see the cast."""
    pytest.importorskip("peft")
    model = _float16_bias_model("all")
    input_ids = torch.randint(0, 64, (1, 5))
    with torch.no_grad():
        expected = model(input_ids=input_ids).logits
    out = _replicate_on_cpu(model)(input_ids=input_ids).logits
    assert out.dtype == torch.float16
    torch.testing.assert_close(out, expected)
    out.float().sum().backward()
    masters = _trainable_biases(model)
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in masters.values())


def _hub_kernel_func_pickle():
    """pickle, plus the hub `kernels` function modules by reference to their module global.

    With `kernels` installed, transformers turns e.g. `apply_rotary_pos_emb` into one instance of a class local to
    `_create_func_module`, which every attention holds, so no model pickles there. Every other object pickles as
    usual."""
    import importlib
    import pickle
    import sys
    import types

    where = {}
    for name, module in list(sys.modules.items()):
        if module is None or not name.startswith("transformers.models."):
            continue
        for attr, value in list(vars(module).items()):
            if isinstance(value, torch.nn.Module) and "<locals>" in type(value).__qualname__:
                where[id(value)] = (name, attr)

    class Pickler(pickle.Pickler):
        def reducer_override(self, obj):
            if id(obj) in where:
                name, attr = where[id(obj)]
                return getattr, (importlib.import_module(name), attr)
            if isinstance(obj, types.ModuleType) and obj.__name__ in {name for name, _ in where.values()}:
                return importlib.import_module, (obj.__name__,)
            return NotImplemented

    module = types.ModuleType("pickle")
    module.Pickler = Pickler
    return module


def test_float16_bias_master_keeps_state_dict_and_pickles():
    """state_dict keys and dtypes unchanged; `.bias` outside forward is the float32 Parameter."""
    pytest.importorskip("peft")
    import copy
    import io

    plain = _lora(_tiny_llama(dtype=torch.float16), bias="all")
    model = _float16_bias_model("all")
    assert list(model.state_dict()) == list(plain.state_dict())
    q_proj = model.base_model.model.model.layers[0].self_attn.q_proj.base_layer
    assert type(q_proj).__name__ == "Linear" and isinstance(q_proj, torch.nn.Linear)
    assert q_proj.bias is q_proj._parameters["bias"] and q_proj.bias.dtype == torch.float32
    assert {model.state_dict()[n].dtype for n in _trainable_biases(model)} == {torch.float32}
    input_ids = torch.randint(0, 64, (1, 5))
    with torch.no_grad():
        expected = model(input_ids=input_ids).logits
    buffer = io.BytesIO()
    torch.save(model, buffer, pickle_module=_hub_kernel_func_pickle())
    buffer.seek(0)
    for clone in (copy.deepcopy(model), torch.load(buffer, weights_only=False)):
        with torch.no_grad():
            torch.testing.assert_close(clone(input_ids=input_ids).logits, expected)


class _AttentionNet(torch.nn.Module):
    """A LoRA target feeding nn.MultiheadAttention, which reads out_proj.bias functionally."""

    def __init__(self, add_bias_kv):
        super().__init__()
        from transformers import PretrainedConfig

        self.config = PretrainedConfig(torch_dtype=torch.float16)
        self.fc = torch.nn.Linear(16, 16)
        self.attn = torch.nn.MultiheadAttention(16, 4, batch_first=True, add_bias_kv=add_bias_kv)

    def forward(self, x):
        h = self.fc(x)
        return self.attn(h, h, h, need_weights=False)[0]


@pytest.mark.parametrize("add_bias_kv", [False, True])
def test_float16_bias_master_multihead_attention(add_bias_kv):
    """nn.MultiheadAttention reads all its biases functionally: all must be cast."""
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.training_utils import prepare_model_for_training

    torch.manual_seed(0)
    model = get_peft_model(_AttentionNet(add_bias_kv).half(), LoraConfig(r=4, target_modules=["fc"], bias="all"))
    # PEFT < 0.19 also marks in_proj_bias / bias_k / bias_v ("bias" in name); later only names ending ".bias".
    peft_biases = {n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n}
    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False, full_finetuning=False,
    )
    masters = {n: p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n}
    assert set(masters) == peft_biases
    assert {"base_model.model.fc.base_layer.bias", "base_model.model.attn.out_proj.bias"} <= peft_biases
    assert {p.dtype for p in masters.values()} == {torch.float32}
    x = torch.randn(2, 3, 16, dtype=torch.float16)
    out = model(x)
    assert out.dtype == torch.float16
    out.float().sum().backward()
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in masters.values())
    attn = model.base_model.model.attn
    assert attn.in_proj_bias is attn._parameters["in_proj_bias"]
    assert attn.out_proj.bias is attn.out_proj._parameters["bias"]
    model.eval()
    with torch.no_grad():
        assert model(x).dtype == torch.float16


def test_float16_bias_master_survives_unmerge_in_forward():
    """PEFT unmerge writes base_layer.bias.data under disable_adapter: it must reach the master."""
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.training_utils import prepare_model_for_training

    torch.manual_seed(0)
    try:
        model = get_peft_model(_tiny_llama(dtype=torch.float16), LoraConfig(
            r=8, lora_alpha=8, bias="all", lora_bias=True, target_modules=["q_proj", "v_proj"],
        ))
    except TypeError:
        pytest.skip("this PEFT has no lora_bias")
    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False, full_finetuning=False,
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.25)
    masters = {n: p.detach().clone() for n, p in _trainable_biases(model).items() if "lora_" not in n}
    input_ids = torch.randint(0, 64, (1, 5))
    with torch.no_grad():
        with model.disable_adapter():
            expected = model(input_ids=input_ids).logits
        model.base_model.merge_adapter()
        with model.disable_adapter():
            out = model(input_ids=input_ids).logits
    after = _trainable_biases(model)
    # Merging rounds the float16 base weights (~1e-4); a stuck LoRA bias delta is ~0.2.
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=1e-2)
    for n, b in masters.items():
        torch.testing.assert_close(after[n].detach(), b, atol=1e-6, rtol=0)


def test_float16_bias_master_peft_multihead_attention():
    """PEFT's lora.MultiheadAttention: the base attention still casts out_proj's bias."""
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.training_utils import prepare_model_for_training

    torch.manual_seed(0)
    try:
        model = get_peft_model(_AttentionNet(False).half(), LoraConfig(r=4, target_modules=["attn"], bias="all"))
    except (ValueError, TypeError):
        pytest.skip("this PEFT has no LoRA for nn.MultiheadAttention")
    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False, full_finetuning=False,
    )
    masters = {n: p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n}
    assert any(n.endswith(("out_proj.bias", "out_proj.base_layer.bias")) for n in masters)
    assert {p.dtype for p in masters.values()} == {torch.float32}
    x = torch.randn(2, 3, 16, dtype=torch.float16)
    out = model(x)
    assert out.dtype == torch.float16
    out.float().sum().backward()
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in masters.values())
    with torch.no_grad():
        assert model.eval()(x).dtype == torch.float16


def test_float16_bias_master_interrupt_does_not_leak_the_cast_model_wide():
    """A KeyboardInterrupt mid-forward leaves marks pushed; the next forward clears them."""
    pytest.importorskip("peft")
    model = _float16_bias_model("all")
    layers = model.base_model.model.model.layers
    interrupted = layers[0].mlp.down_proj.base_layer
    hook = interrupted.register_forward_pre_hook(
        lambda module, args: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        model(input_ids=torch.randint(0, 64, (1, 5)))
    hook.remove()
    other = layers[1].self_attn.q_proj.base_layer
    assert other.bias is other._parameters["bias"] and other.bias.dtype == torch.float32
    model(input_ids=torch.randint(0, 64, (1, 5))).logits.float().sum().backward()
    assert other._parameters["bias"].grad.dtype == torch.float32
    assert interrupted.bias is interrupted._parameters["bias"]
