# SPDX-License-Identifier: AGPL-3.0-only
import pytest


@pytest.fixture(autouse=True, scope="module")
def _install_shim():
    # Lets unsloth_zoo.mlx.trainer import on Linux.
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


CHATML = (
    "{%- for m in messages %}"
    "{%- if m['role'] == 'user' %}{{ '<|im_start|>user\n' + m['content'] + '<|im_end|>\n' }}"
    "{%- else %}{{ '<|im_start|>assistant\n' + m['content'] + '<|im_end|>\n' }}"
    "{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{%- endif %}"
)
INST = (
    "{%- for m in messages %}"
    "{%- if m['role'] == 'user' %}{{ '[INST]' + m['content'] + '[/INST]' }}"
    "{%- else %}{{ m['content'] + '</s>' }}"
    "{%- endif %}{%- endfor %}"
)


def _new_tok():
    # Built here: a tokenizer looked up in the Hub cache left every test skipped where nothing was cached.
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    core = Tokenizer(models.BPE(vocab = {letter: i for i, letter in enumerate(letters)}, merges = []))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    core.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object = core, bos_token = "<s>", eos_token = "</s>")
    tok.add_special_tokens({"additional_special_tokens": [
        "<|im_start|>", "<|im_end|>", "[INST]", "[/INST]"]})
    return tok


def _new_tok_with(template):
    tok = _new_tok(); tok.chat_template = template; return tok


def _new_tok_none():
    tok = _new_tok(); tok.chat_template = None; return tok


def _load():
    import unsloth_zoo.mlx.trainer as T
    from unsloth_zoo.dataset_utils import get_chat_template_parts
    return T, get_chat_template_parts


class _Args:
    def __init__(self, chat_template=None, vlm_chat_template=None):
        self.chat_template = chat_template
        self.vlm_chat_template = vlm_chat_template


class _Model:
    _hf_repo = "unsloth/fake"
    _config = {"model_type": "fake"}


class _Trainer:
    def __init__(self, tokenizer, args, is_vlm=False, processor=None):
        self.tokenizer = tokenizer
        self.args = args
        self._is_vlm = is_vlm
        self.processor = processor
        self.model = _Model()


class _ProcessorOnly:
    def __init__(self, inner_tok, render_tok):
        self.tokenizer = inner_tok
        self.image_processor = object()
        self.chat_template = render_tok.chat_template
        self._render_tok = render_tok

    def apply_chat_template(self, messages, **kwargs):
        return self._render_tok.apply_chat_template(messages, **kwargs)


def test_text_override_detects_from_configured_template():
    T, get_parts = _load()

    native = _new_tok(); native.chat_template = CHATML
    override = _new_tok(); override.chat_template = INST
    native_markers = get_parts(native)
    override_markers = get_parts(override)
    assert native_markers != override_markers, (native_markers, override_markers)

    tok0 = _new_tok(); tok0.chat_template = CHATML
    tr0 = _Trainer(tok0, _Args(chat_template=None))
    resolved0 = T._resolve_response_mask_tokenizer(tok0)
    detect0 = T._resolve_autodetect_template_source(tr0, tok0, resolved0)
    assert get_parts(detect0) == native_markers

    tok1 = _new_tok(); tok1.chat_template = CHATML
    tr1 = _Trainer(tok1, _Args(chat_template=INST))
    resolved1 = T._resolve_response_mask_tokenizer(tok1)
    detect1 = T._resolve_autodetect_template_source(tr1, tok1, resolved1)
    assert get_parts(detect1) == override_markers


def test_vlm_processor_only_template_is_used_for_detection():
    T, get_parts = _load()

    inner = _new_tok(); inner.chat_template = None
    render = _new_tok(); render.chat_template = INST
    proc = _ProcessorOnly(inner, render)
    expected = get_parts(proc)

    resolved = T._resolve_response_mask_tokenizer(proc)
    assert resolved is inner
    with pytest.raises(Exception):
        get_parts(resolved)

    tr = _Trainer(proc, _Args(), is_vlm=True, processor=proc)
    detect = T._resolve_autodetect_template_source(tr, proc, resolved)
    assert detect is proc
    assert get_parts(detect) == expected

    fn = T.train_on_responses_only(tr, return_function=True)
    assert callable(fn)


def test_vlm_override_aligns_with_who_applies_the_mask():
    T, get_parts = _load()

    trainer_proc = _ProcessorOnly(_new_tok_none(), _new_tok_with(CHATML))
    override_proc = _ProcessorOnly(_new_tok_none(), _new_tok_with(INST))
    tr = _Trainer(trainer_proc, _Args(), is_vlm=True, processor=trainer_proc)
    resolved = T._resolve_response_mask_tokenizer(override_proc)

    detect = T._resolve_autodetect_template_source(tr, override_proc, resolved, return_function=True)
    assert detect is override_proc

    # With return_function=False the trainer renders batches with trainer.processor.
    detect = T._resolve_autodetect_template_source(tr, override_proc, resolved, return_function=False)
    assert detect is trainer_proc


def test_explicit_markers_bypass_template_resolution():
    T, _ = _load()
    inner = _new_tok(); inner.chat_template = None
    proc = _ProcessorOnly(inner, _new_tok())
    proc.chat_template = None
    tr = _Trainer(proc, _Args(), is_vlm=True, processor=proc)
    fn = T.train_on_responses_only(
        tr, instruction_part="[INST]", response_part="[/INST]",
        return_function=True,
    )
    assert callable(fn)


MISTRAL = (
    "{{ bos_token }}{% for m in messages %}"
    "{% if m['role'] == 'user' %}{{ '[INST] ' + m['content'] + ' [/INST]' }}"
    "{% elif m['role'] == 'assistant' %}{{ m['content'] + eos_token }}{% endif %}{% endfor %}"
)


def test_headerless_template_marker_excludes_eos():
    """add_generation_prompt is a no-op here, so detection must reach the fallback."""
    _, get_parts = _load()
    tok = _new_tok(); tok.chat_template = MISTRAL
    ins, res = get_parts(tok)
    assert tok.eos_token not in ins, (ins, res)
    assert ins.strip() == "[INST]" and res.strip() == "[/INST]"


HEADER_EOS = (
    "{% for m in messages %}"
    "{% if m['role'] == 'user' %}{{ '<|user|>' + m['content'] }}"
    "{% else %}{{ '<|assistant|>' + m['content'] + eos_token }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"
)


def test_header_equals_respgap_strips_eos_from_instruction_marker():
    """Gluing eos onto the instruction marker would mask non-final assistant eos."""
    _, get_parts = _load()
    tok = _new_tok()
    tok.add_special_tokens({"additional_special_tokens": ["<|user|>", "<|assistant|>"]})
    tok.chat_template = HEADER_EOS
    ins, res = get_parts(tok)
    assert tok.eos_token not in ins, (ins, res)
    assert ins == "<|user|>" and res == "<|assistant|>"


def test_chat_template_override_clears_stale_cached_markers():
    T, _ = _load()
    tok = _new_tok(); tok.chat_template = CHATML
    tok._unsloth_input_part = "OLD_USER"; tok._unsloth_output_part = "OLD_ASST"
    tr = _Trainer(tok, _Args(chat_template=INST))
    resolved = T._resolve_response_mask_tokenizer(tok)
    out = T._resolve_autodetect_template_source(tr, tok, resolved)
    assert not hasattr(out, "_unsloth_input_part")
    assert not hasattr(out, "_unsloth_output_part")


def test_unsloth_template_override_preserves_fresh_markers(monkeypatch):
    T, _ = _load()
    tok = _new_tok(); tok.chat_template = CHATML
    tok._unsloth_input_part = "STALE_U"; tok._unsloth_output_part = "STALE_A"

    def fake_normalize(target, **kw):  # simulate get_chat_template setting fresh markers
        target._unsloth_input_part = "FRESH_U"; target._unsloth_output_part = "FRESH_A"
        return target
    monkeypatch.setattr(T, "normalize_mlx_chat_template", fake_normalize)

    tr = _Trainer(tok, _Args(chat_template="some-unsloth-template"))
    resolved = T._resolve_response_mask_tokenizer(tok)
    out = T._resolve_autodetect_template_source(tr, tok, resolved)
    assert out._unsloth_input_part == "FRESH_U"
    assert out._unsloth_output_part == "FRESH_A"


def test_processor_template_preferred_over_inner_when_both_present():
    _, get_parts = _load()
    proc = _ProcessorOnly(_new_tok_with(CHATML), _new_tok_with(INST))
    proc.tokenizer.chat_template = CHATML
    assert get_parts(proc) == get_parts(_new_tok_with(INST))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
