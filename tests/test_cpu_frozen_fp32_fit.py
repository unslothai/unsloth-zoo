"""Apple Silicon, Windows (x86 and ARM) and Linux x86 with AVX-512 (no native bf16): a bf16 checkpoint's frozen projections stay float32 when
the float32 model fits in a quarter of the free RAM (no per-call upcast), bf16-stored otherwise and on other hosts;
UNSLOTH_CPU_FROZEN_BF16 still decides."""
import pytest
import torch


@pytest.fixture(autouse = True)
def _windows_x86(monkeypatch):
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "_fp32_frozen_storage_pays", lambda: True)


class _StubTokenizer:
    pad_token, pad_token_id, eos_token, padding_side = "<pad>", 0, "</s>", "right"

    def __len__(self):
        return 64

    def save_pretrained(self, *a, **k):
        pass


def _config():
    from transformers import LlamaConfig
    return LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
                       num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64,
                       tie_word_embeddings = False)


@pytest.fixture(scope = "module")
def checkpoint(tmp_path_factory):
    """A tiny bf16 Llama checkpoint on disk, loaded by the real transformers from_pretrained."""
    from transformers import LlamaForCausalLM
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny_bf16_llama")
    LlamaForCausalLM(_config()).to(torch.bfloat16).save_pretrained(path)
    return str(path)


def _load(monkeypatch, path, env, available):
    import transformers
    from unsloth_zoo.cpu import loader
    if env is None:
        monkeypatch.delenv("UNSLOTH_CPU_FROZEN_BF16", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_CPU_FROZEN_BF16", env)
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: False)
    monkeypatch.setattr(loader, "available_ram", lambda: available)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer())
    model, _ = loader.FastCPUModel.from_pretrained(path, load_in_4bit = False)
    return model


def _stored(model):
    from unsloth_zoo.cpu.ops import Bf16StoredLinear
    return sum(isinstance(m, Bf16StoredLinear) and m.weight.dtype == torch.bfloat16 for m in model.modules())


def _fp32_bytes():
    from unsloth_zoo.cpu.loader import _dense_parameter_count
    return 4 * _dense_parameter_count(_config())


@pytest.mark.parametrize("env, ram, stored, mode", [
    (None, "fits", 0, None),            # fits: float32, no upcast per call
    (None, "short", 14, "training"),    # does not fit: bf16 storage as before
    (None, None, 14, "training"),       # free RAM unknown: as before
    ("training", "fits", 14, "training"),  # kill switch: the previous default whatever the RAM
    ("1", "fits", 14, "forced"),
    ("0", "short", 0, None),
])
def test_frozen_storage_follows_the_ram_fit(monkeypatch, capsys, checkpoint, env, ram, stored, mode):
    available = None if ram is None else (4 * _fp32_bytes() if ram == "fits" else 4 * _fp32_bytes() - 1)
    model = _load(monkeypatch, checkpoint, env, available)
    assert _stored(model) == stored
    assert getattr(model, "_unsloth_cpu_frozen_bf16", None) == mode
    assert ("frozen weights kept in float32" in capsys.readouterr().out) == (env is None and ram == "fits")
    assert all(p.dtype == torch.float32 for n, p in model.named_parameters() if "proj" not in n)


def test_quarter_of_free_ram_is_the_bound():
    from unsloth_zoo.cpu import loader
    need = _fp32_bytes()
    original = loader.available_ram
    try:
        loader.available_ram = lambda: 4 * need
        assert loader._fp32_weights_fit("x", None, None, False, config = _config()) == (need, 4 * need)
        loader.available_ram = lambda: 4 * need - 1
        assert loader._fp32_weights_fit("x", None, None, False, config = _config()) is None
    finally:
        loader.available_ram = original


def test_several_training_processes_keep_bf16_storage(monkeypatch):
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "available_ram", lambda: 1 << 50)
    assert loader._fp32_weights_fit("x", None, None, False, config = _config()) is not None
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert loader._fp32_weights_fit("x", None, None, False, config = _config()) is None


def test_float32_and_bf16_stored_give_the_same_loss_and_lora_grads(monkeypatch, checkpoint):
    """The two storages hold the same bf16 values; from the same adapter weights the float32 path trains identically
    (bit for bit). Only the fresh adapter's init differs: PEFT draws it in the base weight's dtype, so bf16 storage
    rounds lora_A's init to bf16 and float32 storage keeps it float32 (as UNSLOTH_CPU_FROZEN_BF16=0 does)."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(1)
    ids = torch.randint(0, 64, (2, 12))
    peft_models = []
    for ram in ("fits", "short"):
        model = _load(monkeypatch, checkpoint, None, 4 * _fp32_bytes() if ram == "fits" else 1)
        model.train()
        torch.manual_seed(2)
        config = LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj", "down_proj"],
                            lora_dropout = 0.0, init_lora_weights = False)
        peft_models.append(get_peft_model(model, config))
    fp32, stored = peft_models
    assert _stored(fp32) == 0 and _stored(stored) == 14
    lora_a = [p for n, p in stored.named_parameters() if "lora_A" in n]
    assert lora_a and all(torch.equal(p, p.bfloat16().float()) for p in lora_a)
    assert not all(torch.equal(p, p.bfloat16().float()) for n, p in fp32.named_parameters() if "lora_A" in n)
    stored.load_state_dict(fp32.state_dict(), strict = False)  # same adapter weights in both
    results = []
    for peft in (fp32, stored):
        out = peft(input_ids = ids, labels = ids)
        out.loss.backward()
        results.append((out.loss.detach(), {n: p.grad.clone() for n, p in peft.named_parameters() if p.requires_grad}))
    (loss_a, grads_a), (loss_b, grads_b) = results
    assert torch.equal(loss_a, loss_b)
    assert grads_a.keys() == grads_b.keys() and len(grads_a) == 12
    for name in grads_a:
        assert torch.equal(grads_a[name], grads_b[name]), name


def test_other_hosts_keep_bf16_storage(monkeypatch, checkpoint):
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "_fp32_frozen_storage_pays", lambda: False)
    model = _load(monkeypatch, checkpoint, None, 4 * _fp32_bytes())
    assert _stored(model) == 14 and model._unsloth_cpu_frozen_bf16 == "training"


def _host(monkeypatch, plat, machine, build, flags = frozenset()):
    import platform
    import sys
    import sysconfig
    from unsloth_zoo.cpu import runtime
    monkeypatch.setattr(sys, "platform", plat)
    monkeypatch.setattr(platform, "machine", lambda m = machine: m)
    monkeypatch.setattr(sysconfig, "get_platform", lambda b = build: b)
    monkeypatch.setattr(runtime, "cpu_flags", lambda f = flags: f)
    _clear_machine_cache()


def _clear_machine_cache():
    from unsloth_zoo.cpu import runtime
    cached = getattr(runtime, "cpu_machine", None)
    if cached is not None:
        cached.cache_clear()


def test_fp32_frozen_storage_pays_on_windows_x86_avx512_linux_and_apple_silicon(monkeypatch):
    from unsloth_zoo.cpu import loader
    monkeypatch.undo()  # the real check, not the autouse stand-in
    avx512 = frozenset({"avx2", "avx512f", "avx512bw"})
    avx2 = frozenset({"avx2", "fma"})
    try:
        for plat, machine, build, flags, expected in (
            ("win32", "AMD64", "win-amd64", avx2, True), ("win32", "x86_64", "win-amd64", avx512, True),
            # Windows on ARM: emulated x64 Python and native arm64 Python both upcast bf16 weights on every call.
            ("win32", "ARM64", "win-amd64", frozenset(), True),
            ("win32", "ARM64", "win-arm64", frozenset(), True),
            ("linux", "x86_64", "linux-x86_64", avx512, True),   # Xeon 8370C / 8573C without bf16: fp32 decode faster
            ("linux", "x86_64", "linux-x86_64", avx2, False),    # EPYC 7763: fp32 decode reads 2x the bytes
            ("linux", "x86_64", "linux-x86_64", frozenset(), False),
            ("linux", "aarch64", "linux-aarch64", frozenset({"asimd", "avx512f"}), False),
            ("darwin", "x86_64", "macosx-10.9-x86_64", avx512, False),
            ("darwin", "arm64", "macosx-11.0-arm64", frozenset(), True),    # Apple Silicon: no per-call upcast
            ("darwin", "aarch64", "macosx-11.0-arm64", frozenset(), True),
        ):
            _host(monkeypatch, plat, machine, build, flags)
            assert loader._fp32_frozen_storage_pays() is expected, (plat, machine, build, sorted(flags))
    finally:
        monkeypatch.undo()
        _clear_machine_cache()


def test_cpu_machine_names_the_interpreter_build_on_windows(monkeypatch):
    from unsloth_zoo.cpu import runtime
    try:
        for plat, machine, build, expected in (
            ("win32", "ARM64", "win-amd64", "amd64"),
            ("win32", "ARM64", "win-arm64", "arm64"),
            ("win32", "AMD64", "win32", "x86"),
            ("win32", "AMD64", "mingw_x86_64", "amd64"),  # unknown tag: platform.machine()
            ("linux", "aarch64", "linux-x86_64", "aarch64"),
            ("darwin", "arm64", "macosx-11.0-universal2", "arm64"),
        ):
            _host(monkeypatch, plat, machine, build)
            assert runtime.cpu_machine() == expected, (plat, machine, build)
    finally:
        monkeypatch.undo()
        _clear_machine_cache()


def test_windows_on_arm_x64_python_loads_frozen_weights_in_float32(monkeypatch, capsys, checkpoint):
    """Real gate: x64 and native arm64 Python on Windows on ARM store frozen weights in float32; the kill switch keeps bf16."""
    monkeypatch.undo()  # the real gate, not the autouse stand-in
    try:
        for build, env, stored in (("win-amd64", None, 0), ("win-amd64", "training", 14), ("win-arm64", None, 0),
                                   ("win-arm64", "training", 14)):
            _host(monkeypatch, "win32", "ARM64", build)
            model = _load(monkeypatch, checkpoint, env, 4 * _fp32_bytes())
            assert _stored(model) == stored, (build, env)
            assert ("frozen weights kept in float32" in capsys.readouterr().out) == (stored == 0), (build, env)
            monkeypatch.undo()
    finally:
        monkeypatch.undo()
        _clear_machine_cache()
