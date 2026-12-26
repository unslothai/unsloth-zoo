# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import types


import unsloth_zoo.vllm_utils as vu

BOS = "<|begin_of_text|>"


class _Tok:

    def __init__(self, bos = BOS, adds = True):
        self.bos_token, self.bos_token_id, self.adds = bos, (1 if bos else None), adds

    def __call__(self, text, add_special_tokens = True):
        ids = []
        while self.bos_token and text.startswith(self.bos_token):
            ids.append(1)
            text = text[len(self.bos_token):]
        ids += [ord(c) for c in text]
        if add_special_tokens and self.adds and self.bos_token:
            ids = [1] + ids
        return types.SimpleNamespace(input_ids = ids)


class _LLM:

    def __init__(self, tok):
        self.tok, self.seen = tok, []

    def get_tokenizer(self):
        return self.tok

    def generate(self, prompts, sampling_params = None, tokenization_kwargs = None, **kwargs):
        add = (tokenization_kwargs or {}).get("add_special_tokens", True)
        single = isinstance(prompts, (str, dict))
        out = []
        for p in ([prompts] if single else prompts):
            if isinstance(p, dict) and "prompt_token_ids" in p:
                ids = list(p["prompt_token_ids"])
            else:
                ids = self.tok(p["prompt"] if isinstance(p, dict) else p, add_special_tokens = add).input_ids
            self.seen.append(ids)
            out.append(types.SimpleNamespace(prompt_token_ids = ids))
        return out


def _bos_count(ids):
    n = 0
    while n < len(ids) and ids[n] == 1:
        n += 1
    return n


def test_chat_text_prompt_gets_one_bos_and_matches_trainer_tokenization():
    tok = _Tok()
    llm = vu._install_single_bos_generate(_LLM(tok))
    text = BOS + "<|start_header_id|>user"
    trainer_ids = tok(text, add_special_tokens = False).input_ids
    out = llm.generate([text, {"prompt": text, "multi_modal_data": {}}], None)
    assert [o.prompt_token_ids for o in out] == [trainer_ids, trainer_ids]
    assert llm.generate(text)[0].prompt_token_ids == trainer_ids
    assert _bos_count(trainer_ids) == 1


def test_unchanged_inputs():
    tok = _Tok()
    llm = vu._install_single_bos_generate(_LLM(tok))
    assert llm.generate(["hi"])[0].prompt_token_ids == [1] + [ord("h"), ord("i")]
    assert llm.generate([{"prompt_token_ids": [1, 1, 5]}])[0].prompt_token_ids == [1, 1, 5]
    assert _bos_count(llm.generate([BOS + BOS + "x"])[0].prompt_token_ids) == 2
    assert llm.generate([BOS + "x"], tokenization_kwargs = {"add_special_tokens": False})[0].prompt_token_ids == [1, ord("x")]


def test_opt_out_and_tokenizers_without_bos(monkeypatch):
    tok = _Tok()
    llm = vu._install_single_bos_generate(_LLM(tok))
    monkeypatch.setenv("UNSLOTH_VLLM_SINGLE_BOS", "0")
    assert _bos_count(llm.generate([BOS + "x"])[0].prompt_token_ids) == 2
    for t in (_Tok(bos = None), _Tok(adds = False)):
        raw = _LLM(t)
        gen = raw.generate
        assert vu._install_single_bos_generate(raw).generate == gen
    assert vu._install_single_bos_generate(llm).generate is llm.generate
    engine = types.SimpleNamespace(add_request = lambda *a, **k: None, step = lambda: [])
    assert vu._install_single_bos_generate(engine) is engine and not hasattr(engine, "generate")


class _RendererLLM(_LLM):
    """vLLM >= 0.2x: the renderer's default decides add_special_tokens."""

    def __init__(self, tok, default_add):
        super().__init__(tok)
        self.renderer = types.SimpleNamespace(
            default_cmpl_tok_params = types.SimpleNamespace(add_special_tokens = default_add),
        )

    def generate(self, prompts, sampling_params = None, tokenization_kwargs = None, **kwargs):
        add = (tokenization_kwargs or {}).get("add_special_tokens", self.renderer.default_cmpl_tok_params.add_special_tokens)
        single = isinstance(prompts, (str, dict))
        out = []
        for p in ([prompts] if single else list(prompts)):
            text = p["prompt"] if isinstance(p, dict) else p
            ids = self.tok(text, add_special_tokens = add).input_ids
            if not ids:
                raise ValueError("The decoder prompt cannot be empty")
            self.seen.append(ids)
            out.append(types.SimpleNamespace(prompt = text, prompt_token_ids = ids))
        return out


def test_renderer_without_special_tokens_keeps_the_prompt_bos():
    # Gemma 4 IT / PaliGemma style: vLLM adds no BOS, so stripping would leave none.
    tok = _Tok(bos = "<bos>")
    llm = vu._install_single_bos_generate(_RendererLLM(tok, default_add = False))
    text = "<bos><|turn>user"
    trainer_ids = tok(text, add_special_tokens = False).input_ids
    out = llm.generate([text, {"prompt": text, "multi_modal_data": {}}])
    assert [o.prompt_token_ids for o in out] == [trainer_ids, trainer_ids]
    assert _bos_count(trainer_ids) == 1
    assert llm.generate("<bos>")[0].prompt_token_ids == [1]
    ids = llm.generate([text], tokenization_kwargs = {"add_special_tokens": True})[0].prompt_token_ids
    assert ids == trainer_ids


def test_renderer_with_special_tokens_restores_output_prompt_and_takes_any_sequence():
    import collections
    tok = _Tok()
    llm = vu._install_single_bos_generate(_RendererLLM(tok, default_add = True))
    text = BOS + "<|start_header_id|>user"
    trainer_ids = tok(text, add_special_tokens = False).input_ids
    out = llm.generate(collections.UserList([text]))
    assert out[0].prompt_token_ids == trainer_ids
    assert out[0].prompt == text
    assert llm.generate({"prompt": text})[0].prompt == text


def test_async_engine_is_left_alone():
    class _AsyncLLM:
        def __init__(self):
            self.tokenizer_calls = 0

        def get_tokenizer(self):
            self.tokenizer_calls += 1
            return _Tok()

        async def generate(self, prompt, sampling_params, request_id, **kwargs):
            yield prompt

    import asyncio, inspect
    engine = _AsyncLLM()
    gen = engine.generate
    assert vu._install_single_bos_generate(engine).generate == gen
    assert inspect.isasyncgenfunction(engine.generate) and engine.tokenizer_calls == 0

    async def _first():
        async for out in engine.generate(prompt = BOS + "x", sampling_params = None, request_id = "r1"):
            return out
    assert asyncio.run(_first()) == BOS + "x"
