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

import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch


def _vllm_utils():
    return pytest.importorskip("unsloth_zoo.vllm_utils")


_COMPILED_SOURCE = '''
import torch
ALL_ATTENTION_FUNCTIONS = {"vllm": lambda *a, **k: (a[1], None)}

def ToyAttention_forward(self, hidden_states, **kwargs):
    attention_interface = ALL_ATTENTION_FUNCTIONS["vllm"]
    out, _ = attention_interface(self, hidden_states, scaling = self.scaling)
    return out

class ToyAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scaling = 0.125
        self.layer_idx = 0

    def forward(self, hidden_states, **kwargs):
        return ToyAttention_forward(self, hidden_states=hidden_states, **kwargs)

class PlainAttention(torch.nn.Module):
    def forward(self, hidden_states):
        return hidden_states
'''


def _compiled_module(tmp_path, name = "unsloth_compiled_module_toy"):
    path = tmp_path / f"{name}.py"
    path.write_text(_COMPILED_SOURCE)
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_compiled_forward_target_resolves_delegate(tmp_path):
    vllm_utils = _vllm_utils()
    mod = _compiled_module(tmp_path)
    assert vllm_utils._unsloth_compiled_forward_target(mod.ToyAttention.forward) is mod.ToyAttention_forward
    assert vllm_utils._unsloth_compiled_forward_target(mod.PlainAttention.forward) is None


def test_compiled_forward_target_ignores_other_modules(tmp_path):
    vllm_utils = _vllm_utils()
    mod = _compiled_module(tmp_path, name = "some_user_module")
    assert vllm_utils._unsloth_compiled_forward_target(mod.ToyAttention.forward) is None


def test_vllm_attention_fuser_sees_compiled_forward(tmp_path):
    vllm_utils = _vllm_utils()
    attention = pytest.importorskip("vllm.model_executor.models.transformers.fusers.attention")
    mod = _compiled_module(tmp_path, name = "unsloth_compiled_module_toy_fuser")
    original = getattr(attention.interface_call, "__unsloth_original__", attention.interface_call)
    # Unpatched vLLM misses the dispatch here: the reported load failure.
    assert original(mod.ToyAttention.forward) is None
    assert vllm_utils.patch_vllm_transformers_attention_interface()
    call = attention.interface_call(mod.ToyAttention.forward)
    assert call is not None
    fuser = attention.AttentionFuser.match(None, mod.ToyAttention())
    assert fuser is not None and fuser.scale(mod.ToyAttention()) == 0.125
    patched = attention.interface_call
    assert vllm_utils.patch_vllm_transformers_attention_interface()
    assert attention.interface_call is patched


class _Wrapper:
    pass


def _fake_support_torch_compile(cls):
    """Mimics vLLM's support_torch_compile (vllm/compilation/decorators.py)."""
    cls.__bases__ = cls.__bases__ + (_Wrapper,)
    old_init = cls.__init__

    def __init__(self, *args, vllm_config = None, **kwargs):
        if vllm_config is None:
            raise AssertionError("Current vLLM config is not set.")
        old_init(self, *args, **kwargs)

    def __call__(self, *args, **kwargs):
        return ("vllm", super(cls, self).__call__(*args, **kwargs))

    cls.__init__ = __init__
    cls.__call__ = __call__
    cls._ignore_compile = False
    return cls


def test_isolate_vllm_decorated_class_restores_transformers_class():
    vllm_utils = _vllm_utils()

    class ToyModel(torch.nn.Module):
        def __init__(self, scale = 2.0):
            super().__init__()
            self.scale = scale

        def forward(self, x):
            return x * self.scale

    class Owner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = ToyModel(3.0)

    owner = Owner()
    before, bases = dict(ToyModel.__dict__), ToyModel.__bases__
    _fake_support_torch_compile(ToyModel)
    with pytest.raises(AssertionError):
        ToyModel()
    private, moved = vllm_utils._isolate_vllm_decorated_class(owner, ToyModel, before, bases, _Wrapper)
    assert moved == 1
    assert ToyModel.__bases__ == bases and _Wrapper not in ToyModel.__mro__
    assert "_ignore_compile" not in ToyModel.__dict__
    fresh = ToyModel(4.0)
    assert torch.equal(fresh(torch.ones(2)), torch.full((2,), 4.0))
    assert type(owner.model) is private and isinstance(owner.model, ToyModel) and isinstance(owner.model, _Wrapper)
    tag, out = owner.model(torch.ones(2))
    assert tag == "vllm" and torch.equal(out, torch.full((2,), 3.0))
    assert private.forward is not ToyModel.forward
    assert private.forward.__code__ is ToyModel.forward.__code__


def test_isolate_keeps_a_new_vllm_assigned():
    # vLLM 0.35 stub_base_model assigns __new__ on the decorated base model class while the engine builds it.
    vllm_utils = _vllm_utils()

    class ToyModel(torch.nn.Module):
        def __init__(self, scale = 2.0):
            super().__init__()
            self.scale = scale

    class Owner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = ToyModel(3.0)

    owner = Owner()
    before, bases = dict(ToyModel.__dict__), ToyModel.__bases__
    _fake_support_torch_compile(ToyModel)

    def _new(cls, *args, **kwargs):
        return object.__new__(cls)

    ToyModel.__new__ = _new
    vllm_utils._isolate_vllm_decorated_class(owner, ToyModel, before, bases, _Wrapper)
    assert "_ignore_compile" not in ToyModel.__dict__
    assert ToyModel(4.0).scale == 4.0


def test_backend_class_isolation_patch_wraps_base():
    vllm_utils = _vllm_utils()
    base = pytest.importorskip("vllm.model_executor.models.transformers.base")
    assert vllm_utils.patch_vllm_transformers_backend_class_isolation()
    assert getattr(base.Base.__init__, "__unsloth_isolates_classes__", False)
    wrapped = base.Base.__init__
    assert vllm_utils.patch_vllm_transformers_backend_class_isolation()
    assert base.Base.__init__ is wrapped


def _linear(weight, output_sizes = None):
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(weight.clone(), requires_grad = False)
    module.bias = None
    if output_sizes is not None:
        module.output_sizes = output_sizes
    return module


def _vllm_transformers_backend_llama(hf, fused_mlp = True):
    sd = hf.state_dict()
    root, model, layers = torch.nn.Module(), torch.nn.Module(), torch.nn.ModuleList()
    model.embed_tokens = _linear(sd["model.embed_tokens.weight"])
    model.norm = _linear(sd["model.norm.weight"])
    for kk in range(hf.config.num_hidden_layers):
        p = f"model.layers.{kk}"
        layer, attn, mlp = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(attn, name, _linear(sd[f"{p}.self_attn.{name}.weight"]))
        layer.self_attn = attn
        gate, up = sd[f"{p}.mlp.gate_proj.weight"], sd[f"{p}.mlp.up_proj.weight"]
        if fused_mlp:
            mlp.gate_up_proj = _linear(torch.cat([gate, up]), [gate.shape[0], up.shape[0]])
        else:
            mlp.gate_proj, mlp.up_proj = _linear(gate), _linear(up)
        mlp.down_proj = _linear(sd[f"{p}.mlp.down_proj.weight"])
        layer.mlp = mlp
        layer.input_layernorm = _linear(sd[f"{p}.input_layernorm.weight"])
        layer.post_attention_layernorm = _linear(sd[f"{p}.post_attention_layernorm.weight"])
        layers.append(layer)
    model.layers = layers
    root.model = model
    root.lm_head = _linear(sd["lm_head.weight"])
    root.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]} if fused_mlp else {}
    engine = types.SimpleNamespace(model_executor = types.SimpleNamespace(
        driver_worker = types.SimpleNamespace(model_runner = types.SimpleNamespace(model = root))))
    return types.SimpleNamespace(llm_engine = engine)


@pytest.mark.parametrize("fused_mlp", [True, False])
def test_separate_qkv_linears_reach_training(fused_mlp):
    vllm_utils = _vllm_utils()
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    hf = transformers.LlamaForCausalLM(config)
    for param in hf.parameters():
        torch.nn.init.normal_(param)
    state_dict, _ = vllm_utils._get_vllm_state_dict(
        _vllm_transformers_backend_llama(hf, fused_mlp), return_state_dict = True, config = config,
    )
    for kk in range(config.num_hidden_layers):
        keys = [f"model.layers.{kk}.self_attn.{name}.weight" for name in ("q_proj", "k_proj", "v_proj", "o_proj")]
        keys += [f"model.layers.{kk}.mlp.{name}.weight" for name in ("gate_proj", "up_proj", "down_proj")]
        for key in keys:
            assert key in state_dict, key
            assert torch.equal(state_dict[key], hf.state_dict()[key]), key


@pytest.mark.parametrize("attn_implementation, inlined", [("vllm", True), ("sdpa", False)])
def test_disable_unless_decode_inlines_for_vllm_served_modules(attn_implementation, inlined):
    """vLLM traces the modules it serves with fullgraph, which refuses a torch.compiler.disable'd frame."""
    utils = pytest.importorskip("unsloth_zoo.temporary_patches.utils")

    @utils.torch_compiler_disable_unless_decode
    def attention_forward(self, x):
        return x * 2

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(_attn_implementation = attn_implementation)

        def forward(self, x):
            return attention_forward(self, x) + 1

    module = Attention()
    compiled = torch.compile(module, backend = "eager", fullgraph = True)
    torch._dynamo.reset()
    if inlined:
        assert torch.equal(compiled(torch.ones(3)), torch.full((3,), 3.0))
    else:
        # Training keeps the disable, so fullgraph refuses it.
        with pytest.raises(Exception):
            compiled(torch.ones(3))


def _unsloth_fast_forward(self, *args, **kwargs):
    raise AssertionError("Unsloth's fast forward must not run inside vLLM")


_unsloth_fast_forward.__module__ = "unsloth.models.llama"


class _UnslothRotaryEmbedding(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


_UnslothRotaryEmbedding.__module__ = "unsloth.models.llama"


def _tiny_llama_config():
    from transformers import LlamaConfig
    return LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2,
    )


def _has_interface_call(forward):
    """Whether `forward` names ALL_ATTENTION_FUNCTIONS, the marker vLLM >= 0.35's fuser checks (fusers/attention.py)."""
    import ast, inspect, textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(forward))))
    return "ALL_ATTENTION_FUNCTIONS" in {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def test_vllm_gets_stock_classes_for_unsloth_patched_llama(monkeypatch):
    vllm_utils = _vllm_utils()
    modeling_llama = pytest.importorskip("transformers.models.llama.modeling_llama")
    from transformers import AutoModel
    config = _tiny_llama_config()
    for cls in (modeling_llama.LlamaAttention, modeling_llama.LlamaDecoderLayer, modeling_llama.LlamaModel):
        monkeypatch.setattr(cls, "forward", _unsloth_fast_forward)
    monkeypatch.setattr(modeling_llama, "LlamaRotaryEmbedding", _UnslothRotaryEmbedding)
    assert not _has_interface_call(type(AutoModel.from_config(config).layers[0].self_attn).forward)

    with vllm_utils._vllm_stock_hf_model_class(config):
        model = AutoModel.from_config(config)
    attention = model.layers[0].self_attn
    assert _has_interface_call(type(attention).forward)
    for module in (attention, model.layers[0], model):
        assert type(module).forward is not _unsloth_fast_forward
        assert type(module).__module__ == modeling_llama.__name__
    assert type(model.rotary_emb) is not _UnslothRotaryEmbedding
    try:
        from vllm.model_executor.models.transformers.fusers import attention as vllm_attention
    except Exception:
        vllm_attention = None
    if vllm_attention is not None and hasattr(vllm_attention, "interface_call"):
        assert vllm_attention.interface_call(type(attention).forward) is not None
        assert vllm_attention.interface_call(_unsloth_fast_forward) is None

    trained = AutoModel.from_config(config)
    assert type(trained) is modeling_llama.LlamaModel
    assert type(trained.layers[0].self_attn).forward is _unsloth_fast_forward
    assert config.__class__ not in AutoModel._model_mapping._extra_content


def test_vllm_stock_classes_leave_unpatched_models_alone():
    vllm_utils = _vllm_utils()
    modeling_llama = pytest.importorskip("transformers.models.llama.modeling_llama")
    from transformers import AutoModel
    config = _tiny_llama_config()
    assert vllm_utils._unsloth_patched_hf_names(modeling_llama) == []
    with vllm_utils._vllm_stock_hf_model_class(config):
        assert config.__class__ not in AutoModel._model_mapping._extra_content
        model = AutoModel.from_config(config)
    assert type(model) is modeling_llama.LlamaModel


def test_backend_stock_classes_patch_wraps_base():
    vllm_utils = _vllm_utils()
    base = pytest.importorskip("vllm.model_executor.models.transformers.base")
    assert vllm_utils.patch_vllm_transformers_backend_stock_classes()
    assert getattr(base.Base.__init__, "__unsloth_stock_hf_classes__", False)
    wrapped = base.Base.__init__
    assert vllm_utils.patch_vllm_transformers_backend_stock_classes()
    assert base.Base.__init__ is wrapped
