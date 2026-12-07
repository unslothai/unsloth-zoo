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

"""vLLM rollouts must never sample a VLM's image / video / audio placeholder id: a completion holding one makes the
training forward count more placeholders than image features. load_vllm masks them to -inf like padded vocab rows."""

import ast
import copy
import functools
import inspect
import pathlib
from types import SimpleNamespace

import pytest
import torch


def _ns():
    import unsloth_zoo
    path = pathlib.Path(unsloth_zoo.__file__).parent / "vllm_utils.py"
    wanted = {
        "_padded_vocab_ids", "suppress_vllm_padded_vocab", "_multimodal_placeholder_ids",
        "_suppress_vllm_unsampleable_ids",
    }
    tree = ast.parse(path.read_text(encoding = "utf-8-sig"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    nodes += [
        n for n in tree.body
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "_MULTIMODAL_PLACEHOLDER_FIELDS" for t in n.targets)
    ]
    assert {n.name for n in nodes if isinstance(n, ast.FunctionDef)} == wanted
    ns = {"copy": copy, "functools": functools, "inspect": inspect, "torch": torch}
    exec(compile(ast.Module(body = nodes, type_ignores = []), "vllm_utils_helpers", "exec"), ns)
    return ns


IMAGE, VIDEO = 1500, 1501


class _Params:
    def __init__(self, logit_bias = None):
        self.logit_bias = logit_bias


class _Request:
    def __init__(self, params):
        self.sampling_params = copy.copy(params)


class _Client:
    def __init__(self):
        self.seen = []

    def add_request(self, request):
        self.seen.append(request)


class _Model(torch.nn.Module):
    def compute_logits(self, hidden_states):
        logits = torch.zeros(hidden_states.shape[0], 2000)
        logits[:, 7] = 1.0
        logits[:, IMAGE] = 500.0
        logits[:, VIDEO] = 400.0
        return logits


def _llm(in_process = True):
    client = _Client()
    if in_process:
        runner = SimpleNamespace(model = _Model())
        client.engine_core = SimpleNamespace(
            model_executor = SimpleNamespace(driver_worker = SimpleNamespace(model_runner = runner)),
        )
    engine = SimpleNamespace(engine_core = client)
    engine.add_request = lambda params: client.add_request(_Request(params))
    return SimpleNamespace(llm_engine = engine)


def _vlm_config(**fields):
    text = SimpleNamespace(vocab_size = 2000)
    return SimpleNamespace(get_text_config = lambda: text, **fields)


def test_placeholder_ids_from_real_vlm_configs():
    ns = _ns()
    from transformers import AutoConfig, LlamaConfig
    qwen = AutoConfig.for_model("qwen2_5_vl")
    assert ns["_multimodal_placeholder_ids"](qwen) == sorted({qwen.image_token_id, qwen.video_token_id})
    gemma = AutoConfig.for_model("gemma3")
    assert ns["_multimodal_placeholder_ids"](gemma) == [gemma.image_token_index]
    assert ns["_multimodal_placeholder_ids"](LlamaConfig()) == []


def test_placeholder_ids_skip_out_of_vocab_and_bad_values():
    ns = _ns()
    config = _vlm_config(image_token_id = IMAGE, video_token_id = 5000, audio_token_id = -1, image_token_index = None)
    assert ns["_multimodal_placeholder_ids"](config) == [IMAGE]


def test_placeholders_masked_to_neg_inf_on_every_request():
    ns = _ns()
    llm = _llm()
    ns["_suppress_vllm_unsampleable_ids"](llm, _vlm_config(image_token_id = IMAGE, video_token_id = VIDEO))
    llm.llm_engine.engine_core.add_request(_Request(_Params({3: 2.0})))
    bias = llm.llm_engine.engine_core.seen[0].sampling_params.logit_bias
    assert bias == {3: 2.0, IMAGE: float("-inf"), VIDEO: float("-inf")}
    assert llm._unsloth_padded_vocab_bias == ((IMAGE, VIDEO), float("-inf"))
    assert llm._unsloth_placeholder_ids == (IMAGE, VIDEO)


def test_placeholders_masked_in_compute_logits_under_speculative_decoding():
    ns = _ns()
    llm = _llm()
    ns["_suppress_vllm_unsampleable_ids"](llm, _vlm_config(image_token_id = IMAGE, video_token_id = VIDEO), speculative = True)
    model = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner.model
    logits = model.compute_logits(torch.zeros(4, 8))
    assert torch.isneginf(logits[:, [IMAGE, VIDEO]]).all()
    assert int(torch.isneginf(logits).sum()) == 8
    assert logits.argmax(-1).tolist() == [7] * 4
    assert llm._unsloth_padded_vocab_bias == ((IMAGE, VIDEO), float("-inf"))


def test_padded_rows_and_placeholders_share_one_mask():
    ns = _ns()
    llm = _llm()
    config = _vlm_config(image_token_id = IMAGE)
    config.get_text_config().unsloth_vocab_pad_ids = [1990, 1991]
    ns["_suppress_vllm_unsampleable_ids"](llm, config)
    assert llm._unsloth_padded_vocab_bias == ((1990, 1991, IMAGE), float("-inf"))


def test_placeholders_alone_never_fail_an_unpatchable_speculative_engine(capsys):
    ns = _ns()
    llm = _llm(in_process = False)
    out = ns["_suppress_vllm_unsampleable_ids"](llm, _vlm_config(image_token_id = IMAGE), speculative = True)
    assert out is llm
    assert "could sample one" in capsys.readouterr().out
    config = _vlm_config(image_token_id = IMAGE)
    config.get_text_config().unsloth_vocab_pad_ids = [1990]
    with pytest.raises(RuntimeError):
        ns["_suppress_vllm_unsampleable_ids"](llm, config, speculative = True)


def test_text_model_untouched():
    ns = _ns()
    llm = _llm()
    ns["_suppress_vllm_unsampleable_ids"](llm, _vlm_config())
    assert not hasattr(llm, "_unsloth_padded_vocab_bias")
    llm.llm_engine.engine_core.add_request(_Request(_Params()))
    assert llm.llm_engine.engine_core.seen[0].sampling_params.logit_bias is None


def test_load_vllm_routes_through_the_combined_mask():
    import unsloth_zoo
    source = (pathlib.Path(unsloth_zoo.__file__).parent / "vllm_utils.py").read_text(encoding = "utf-8-sig")
    assert "_suppress_vllm_unsampleable_ids(\n            llm, config," in source
