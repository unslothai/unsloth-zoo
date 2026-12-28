# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import hashlib
import importlib.util
import os
import sys

import pytest
import torch
import torch.nn as nn

peft = pytest.importorskip("peft")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, "unsloth_zoo", file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.modules.setdefault("unsloth_zoo.block_swap_disk", _load("unsloth_zoo.block_swap_disk", "block_swap_disk.py"))
sys.modules.setdefault("unsloth_zoo.block_swap_codec", _load("unsloth_zoo.block_swap_codec", "block_swap_codec.py"))
_bs = _load("block_swap_adapter_save_under_test", "block_swap.py")


@pytest.fixture(autouse = True)
def _patched_peft():
    saved = [(m, m.get_peft_model_state_dict) for n, m in list(sys.modules.items())
             if (n == "peft" or n.startswith("peft.")) and hasattr(m, "get_peft_model_state_dict")]
    # An earlier test file may have left peft wrapped; the once-only patch would then keep that wrapper.
    for m, f in saved:
        while getattr(f, "_unsloth_block_swap", False):
            f = f.__wrapped__
        m.get_peft_model_state_dict = f
    _bs._patch_peft_adapter_save()
    yield
    for m, f in saved:
        m.get_peft_model_state_dict = f
    _bs._ADAPTER_SAVE.left = None


class _Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, d, bias = True)
        self.up = nn.Linear(d, d, bias = True)

    def forward(self, x):
        return self.up(self.w(x))


class _Net(nn.Module):
    def __init__(self, n = 3, d = 16):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(d) for _ in range(n)])
        self.head = nn.Linear(d, d)

    def forward(self, x):
        for b in self.layers:
            x = b(x)
        return self.head(x)


class _StandIn:
    def __init__(self, layer):
        self.params = list(_bs._swappable(layer))
        self.index = {id(p): k for k, (_, p) in enumerate(self.params)}
        self.saved = [p.detach().clone() for _, p in self.params]
        self.empties = [torch.empty(0, dtype = p.dtype) for _, p in self.params]
        self.host, self.disk, self.reads = None, object(), 0
        for (_, p), e in zip(self.params, self.empties):
            p.data = e

    def compressed(self):
        return True

    def host_views(self):
        self.reads += 1
        return [t.clone() for t in self.saved]


def _model(bias = "none", modules_to_save = None, seed = 0):
    torch.manual_seed(seed)
    cfg = peft.LoraConfig(r = 4, target_modules = ["w"], bias = bias, modules_to_save = modules_to_save)
    model = peft.get_peft_model(_Net(), cfg)
    for name, p in model.named_parameters():
        p.requires_grad_("lora_" in name or "modules_to_save" in name)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_()
    return model


def _swap(model, idx = (1, 2)):
    sw = _bs.BlockSwap.__new__(_bs.BlockSwap)
    layers = model.base_model.model.layers
    sw.blocks = [_StandIn(layers[i]) for i in idx]
    handles = [layers[i]._register_state_dict_hook(sw._state_dict(k)) for k, i in enumerate(idx)]
    return sw, handles


def _reads(sw):
    return sum(b.reads for b in sw.blocks)


def _sha(path):
    with open(os.path.join(path, "adapter_model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _same(a, b):
    assert set(a) == set(b)
    for k in a:
        assert a[k].shape == b[k].shape and torch.equal(a[k], b[k]), k


def test_lora_bias_none_save_reads_no_swapped_weight_and_is_byte_identical(tmp_path):
    model = _model()
    ref = {k: v.clone() for k, v in peft.get_peft_model_state_dict(model).items()}
    model.save_pretrained(str(tmp_path / "ref"))
    sw, _ = _swap(model)
    got = peft.get_peft_model_state_dict(model)
    assert _reads(sw) == 0
    _same(ref, got)
    model.save_pretrained(str(tmp_path / "swap"))
    assert _reads(sw) == 0
    assert _sha(tmp_path / "ref") == _sha(tmp_path / "swap")
    assert _bs._ADAPTER_SAVE.left is None


class _WithTable(_Net):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 16)


@pytest.mark.parametrize("kw", [
    {"trainable_token_indices": [1, 5]}, {"trainable_token_indices": {"embed_tokens": [1, 5]}},
    {"modules_to_save": ["embed_tokens", "head"]}, {"modules_to_save": ["up"]}, {"use_dora": True},
])
def test_trained_token_rows_and_saved_modules_read_no_swapped_weight(tmp_path, kw):
    torch.manual_seed(0)
    model = peft.get_peft_model(_WithTable(), peft.LoraConfig(r = 4, target_modules = ["w"], **kw))
    ref = {k: v.clone() for k, v in peft.get_peft_model_state_dict(model).items()}
    assert any("lora_" not in k for k in ref) or "use_dora" in kw
    model.save_pretrained(str(tmp_path / "ref"))
    sw, _ = _swap(model)
    _same(ref, peft.get_peft_model_state_dict(model))
    model.save_pretrained(str(tmp_path / "swap"))
    assert _reads(sw) == 0
    assert _sha(tmp_path / "ref") == _sha(tmp_path / "swap")


@pytest.mark.parametrize("kw", [{"bias": "all"}, {"bias": "lora_only"}])
def test_other_configs_still_read_the_swapped_weights(tmp_path, kw):
    model = _model(**kw)
    ref = {k: v.clone() for k, v in peft.get_peft_model_state_dict(model).items()}
    model.save_pretrained(str(tmp_path / "ref"))
    sw, _ = _swap(model)
    got = peft.get_peft_model_state_dict(model)
    assert _reads(sw) == 2
    _same(ref, got)
    model.save_pretrained(str(tmp_path / "swap"))
    assert _sha(tmp_path / "ref") == _sha(tmp_path / "swap")


def test_plain_state_dict_and_explicit_state_dict_still_read_the_weights():
    model = _model()
    ref = {k: v.clone() for k, v in model.state_dict().items()}
    sw, _ = _swap(model)
    sd = model.state_dict()
    assert _reads(sw) == 2
    _same(ref, sd)
    got = peft.get_peft_model_state_dict(model, state_dict = sd)
    assert _reads(sw) == 2 and all(torch.equal(got[k], v) for k, v in
                                   peft.get_peft_model_state_dict(model).items())


def test_flag_is_cleared_after_an_exception():
    model = _model()
    sw, _ = _swap(model)

    def boom(module, state_dict, prefix, local_metadata):
        raise RuntimeError("boom")

    h = model.base_model.model.head._register_state_dict_hook(boom)
    with pytest.raises(RuntimeError, match = "boom"):
        peft.get_peft_model_state_dict(model)
    h.remove()
    assert _bs._ADAPTER_SAVE.left is None
    model.state_dict()
    assert _reads(sw) == 2


@pytest.mark.parametrize("copied", [False, True])
def test_a_kept_placeholder_reselects_from_the_real_weights(copied):
    model = _model()
    ref = {k: v.clone() for k, v in model.state_dict().items()}
    sw, _ = _swap(model)

    def keeps_everything(model, state_dict = None, adapter_name = "default"):
        return {k: v.detach().cpu().contiguous() if copied else v for k, v in model.state_dict().items()}

    got = _bs._wrap_adapter_state_dict(keeps_everything)(model)
    _same(ref, got)
    assert _bs._ADAPTER_SAVE.left is None


@pytest.mark.parametrize("kw", [{}, {"use_dora": True}, {"trainable_token_indices": {"embed_tokens": [1, 5]}},
                                {"modules_to_save": ["up"]}, {"bias": "all"}])
def test_a_state_dict_made_for_the_save_reads_no_swapped_weight(tmp_path, kw):
    torch.manual_seed(0)
    model = peft.get_peft_model(_WithTable(), peft.LoraConfig(r = 4, target_modules = ["w"], **{"bias": "none", **kw}))
    if not kw:
        model.add_adapter("other", peft.LoraConfig(r = 2, target_modules = ["up"]))
    model.save_pretrained(str(tmp_path / "ref"))
    sw, _ = _swap(model)
    model.save_pretrained(str(tmp_path / "swap"), state_dict = _bs.adapter_state_dict(model))
    assert _reads(sw) == (2 if kw.get("bias") == "all" else 0)
    assert _sha(tmp_path / "ref") == _sha(tmp_path / "swap")
    if not kw:
        assert _sha(tmp_path / "ref" / "other") == _sha(tmp_path / "swap" / "other")
    assert _bs._ADAPTER_SAVE.left is None


@pytest.mark.parametrize("why", ["selected", "copied", "dtensor", "not_peft", "no_table_getter"])
def test_a_state_dict_made_for_the_save_reads_what_peft_can_keep(monkeypatch, why):
    import peft.utils.save_and_load as sl
    model = _model()
    ref = {k: v.clone() for k, v in model.state_dict().items()}
    _swap(model)
    if why in ("selected", "copied"):
        monkeypatch.setattr(sl, "get_peft_model_state_dict", lambda model, state_dict, **_: {
            k: v.clone() if why == "copied" else v for k, v in state_dict.items()})
    elif why == "dtensor":
        DTensor = type("DTensor", (torch.Tensor,), {})
        model.register_buffer("sharded", torch.ones(2).as_subclass(DTensor))
        ref["sharded"] = torch.ones(2)
        monkeypatch.setattr(sl, "get_peft_model_state_dict", lambda *a, **k: pytest.fail("can hang on one rank"))
    elif why == "not_peft":
        model.peft_config = {}
    else:
        def missing():
            raise NotImplementedError

        model.get_input_embeddings = model.get_output_embeddings = missing
    _same(ref, _bs.adapter_state_dict(model))
    assert _bs._ADAPTER_SAVE.left is None


def test_a_state_dict_made_for_the_save_leaves_other_threads_the_weights():
    import threading
    model = _model()
    ref = {k: v.clone() for k, v in model.state_dict().items()}
    _swap(model)
    inside, read, seen = threading.Event(), threading.Event(), []

    def pause(module, state_dict, prefix, local_metadata):
        if threading.current_thread() is saver:
            inside.set()
            read.wait(10)

    model.base_model.model.layers[0]._register_state_dict_hook(pause)
    saver = threading.Thread(target = lambda: seen.append(_bs.adapter_state_dict(model)))
    saver.start()
    assert inside.wait(10)
    try:
        _same(ref, model.state_dict())
    finally:
        read.set()
        saver.join()
    assert seen and any(not v.numel() for v in seen[0].values())


def test_patch_is_idempotent():
    import peft.peft_model as pm
    import peft.utils.save_and_load as sl
    first = sl.get_peft_model_state_dict
    _bs._patch_peft_adapter_save()
    assert sl.get_peft_model_state_dict is first and pm.get_peft_model_state_dict is first
    assert first._unsloth_block_swap and first.__wrapped__ is not None


_cuda = pytest.mark.skipif(not torch.cuda.is_available() or not sys.platform.startswith("linux"),
                           reason = "needs a CUDA / ROCm GPU on Linux")


@_cuda
@pytest.mark.parametrize("tier", ["disk", "compress"])
@pytest.mark.parametrize("bias, extra", [("none", {}), ("all", {}), ("none", {"modules_to_save": ["head"]}),
                                         ("none", {"trainable_token_indices": {"embed_tokens": [1, 5]}})])
def test_real_tiers_adapter_save(monkeypatch, tmp_path, tier, bias, extra):
    bs = _bs
    disk = bs._disk()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_BLOCK_SWAP_COMPRESS", "1" if tier == "compress" else "auto")
    disk._SPILL[:] = []
    torch.manual_seed(0)
    net = _Net(6, 512).to(torch.bfloat16).cuda()
    net.embed_tokens = nn.Embedding(32, 512, dtype = torch.bfloat16, device = "cuda")
    model = peft.get_peft_model(net, peft.LoraConfig(r = 4, target_modules = ["w"], bias = bias, **extra))
    for name, p in model.named_parameters():
        p.requires_grad_("lora_" in name or "modules_to_save" in name or "trainable_tokens_delta" in name)
    model.save_pretrained(str(tmp_path / "ref"))
    layers = model.base_model.model.layers
    if tier == "disk":
        per = bs._Block(layers[1], {}, torch.device("cuda", torch.cuda.current_device())).nbytes()
        monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", str(2 * disk.staging_slot_bytes(per) + 2 * per + 1024))
    counts = {"disk_views": 0, "_region_on": 0}
    for meth in counts:
        orig = getattr(bs._Block, meth)

        def wrap(self, *a, _o = orig, _m = meth, **k):
            counts[_m] += 1
            return _o(self, *a, **k)
        monkeypatch.setattr(bs._Block, meth, wrap)
    sw = bs.BlockSwap(layers, [1, 2, 3, 4, 5], prefetch_depth = 1, device = "cuda")
    try:
        if tier == "disk":
            assert sw.stats()["disk_layers"] >= 3
        else:
            if not sw.compression_stats().get("layers"):
                pytest.skip(reason = "compressed host tier requires a usable codec and pinned host memory")
        counts = dict.fromkeys(counts, 0)
        model.save_pretrained(str(tmp_path / "swap"))
        assert _sha(tmp_path / "ref") == _sha(tmp_path / "swap")
        touched = counts["disk_views"] + counts["_region_on"]
        assert (touched == 0) if bias == "none" else (touched > 0), counts
    finally:
        sw.remove()
        disk._SPILL[:] = []
