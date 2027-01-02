# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

mx = pytest.importorskip("mlx.core", reason="needs real MLX")
nn = pytest.importorskip("mlx.nn", reason="needs real MLX")

from mlx_simulation import mlx_is_simulated  # noqa: E402

if mlx_is_simulated():
    pytest.skip("needs real MLX, the torch shim is installed", allow_module_level=True)

from unsloth_zoo.mlx import distill  # noqa: E402
from unsloth_zoo.mlx.distill import ImagePrompt, ImagePrompts, ToolLoop, check_vision_teacher, place_column_images, row_images  # noqa: E402
from unsloth_zoo.mlx.grpo import _trl_multimodal_messages  # noqa: E402
from unsloth_zoo.mlx.trainer import MLXDistillationTrainer  # noqa: E402


class _Table(nn.Module):

    def __init__(self, vocab, seed):
        super().__init__()
        self.table = 2.0 * mx.random.normal((vocab, vocab), key=mx.random.key(seed))
        self.places = mx.random.normal((32, vocab), key=mx.random.key(seed + 50))

    def __call__(self, ids):
        return self.table[ids] + self.places[:ids.shape[1]]


def _tokenizer(corpus, size):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer, backend.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    backend.train_from_iterator([corpus], trainers.BpeTrainer(
        vocab_size=size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["<eos>"], show_progress=False))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<eos>")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'][0] + ':' + m['content'] + eos_token }}{% endfor %}"
        "{% if add_generation_prompt %}a:{% endif %}")
    return tokenizer


def _spec(**options):
    return distill.GKDSpec(**{**dict(beta=0.5, loss_temperature=1.0, lmbda=0.0, sampling=None,
                                     skip_memory_preflight=True, max_seq_length=16), **options})


def _gkd_loss(teacher, spec, vocab):
    return distill.build_gkd_loss_fn(teacher, spec, vocab_size=vocab, batch_size=2, resident_bytes=0, system_bytes=1 << 50)


def test_sft_distillation_stages_eval_like_train(monkeypatch):
    from unsloth_zoo.mlx import trainer

    data, held = [object()], [object()]
    instance = object.__new__(trainer.MLXTrainer)
    instance.args = trainer.MLXTrainingConfig(output_dir="o", teacher_model_name_or_path="base", gkd_lmbda=1.)
    instance.train_dataset, instance.eval_dataset = data, {"held": held}
    instance.model = instance.tokenizer = instance.processor = instance.formatting_func = None
    monkeypatch.setattr(trainer.MLXGKDTrainer, "_take_processor", lambda *a: (None, None))
    monkeypatch.setattr(trainer, "_vision_distillation_rows", lambda _, rows, *a: tuple(rows))
    instance._stage_sampled_vision_rows(None)
    assert instance.train_dataset == instance._mlx_train_dataset_for_batches == tuple(data)
    assert instance.eval_dataset == {"held": tuple(held)} and not instance._is_vlm
    instance.train_dataset, instance.eval_dataset = later = [object()], {"held": [object()]}
    assert instance.train_dataset == instance._mlx_train_dataset_for_batches == tuple(later[0])
    assert instance.eval_dataset == {"held": tuple(later[1]["held"])}


def test_phi4_distillation_takes_one_kind_of_media_per_batch():
    from unsloth_zoo.mlx import trainer, utils

    processor, staged = SimpleNamespace(image_processor=1, tokenizer=lambda: None, chat_template="t"), SimpleNamespace()
    sft = object.__new__(trainer.MLXTrainer)
    sft.args, sft.processor, sft._image_prompts = SimpleNamespace(), processor, SimpleNamespace(processor=staged)
    for own, other in (({}, {}), ({"w": 1}, {}), ({}, {"w": 1})):
        sft.model = SimpleNamespace(_config={"model_type": "phi4mm"}, _base_weights=own)
        planned = sft._resolve_vlm_processor()
        sft._keep_one_modality(SimpleNamespace(_base_weights=other))
        assert planned._unsloth_one_modality == staged._unsloth_one_modality == bool(own or other)
        assert sft._resolve_vlm_processor()._unsloth_one_modality == bool(own or other)
    sft._grpo_teacher_model, sft.model._base_weights = SimpleNamespace(_base_weights={"w": 1}), {}
    assert sft._switches_modality()
    with pytest.raises(ValueError, match="one set of decoder weights"):
        utils._processor_vlm_inputs(processor, ["a", "b"], [[], [object()]], None)
    utils._check_one_modality([[1], [1]], [[], [1]])
    for images, audio in (([[1], []], [[], [1]]), ([[1], []], [[1], [1]]), ([[], []], [[1], []])):
        with pytest.raises(ValueError, match="one set of decoder weights"):
            utils._check_one_modality(images, audio)


def test_staged_media_counts_the_towers_it_is_first_to_read(monkeypatch):
    checks, teacher = [], _Table(8, 2)
    teacher.tower, teacher._unsloth_unread_modules = nn.Linear(2, 2, bias=False), ("tower",)
    monkeypatch.setattr(distill, "preflight_memory", lambda resident_bytes, **_: checks.append(resident_bytes))
    monkeypatch.setattr(distill, "forward_logits", lambda *_: mx.zeros((1, 3, 8)))
    loss = _gkd_loss(teacher, _spec(), 8)
    for vision, seen in ((None, [0]), ({"pixel_values": None}, [0]), ({"pixel_values": 1}, [0, 16]), ({"pixel_values": 1}, [0, 16])):
        loss(_Table(8, 1), mx.zeros((1, 3), mx.int32), mx.array([[1, 3]]), None, vision)
        assert checks == seen


def test_a_teacher_server_trains_a_vision_student_on_text():
    from unsloth_zoo.mlx.trainer import MLXServerDistillationConfig, MLXServerDistillationTrainer
    config, tokenizer = MLXServerDistillationConfig(output_dir="o", teacher_model_server_url="http://a"), _tokenizer("the cat", 270)
    trainer = object.__new__(MLXServerDistillationTrainer)
    trainer._image_prompts = trainer._recorded_sampler = lambda sampler, mode: sampler
    rows = trainer._distillation_dataset([{"prompt": "the"}], tokenizer, config)
    assert rows[0]["input_ids"] == [*tokenizer.encode("the"), tokenizer.eos_token_id]
    assert trainer._distillation_batch_hook(tokenizer, None) is tokenizer
    picture = {"prompt": "the", "images": [_image("red")]}
    for options in ({"train_dataset": [picture]}, {"train_dataset": [picture], "formatting_func": lambda row: "the"}):
        with pytest.raises(ValueError, match="local teacher"):
            MLXServerDistillationTrainer(nn.Module(), tokenizer, args=config, **options)
    with pytest.raises(TypeError, match="takes no tools"):
        MLXServerDistillationTrainer(nn.Module(), tokenizer, args=config, tools=[print])
    trainer.args = MLXServerDistillationConfig(output_dir="o", temperature=0.5)
    with pytest.raises(ValueError, match="temperature=1.0"):
        trainer._distillation_spec()
    trainer.args = MLXServerDistillationConfig(output_dir="o", generation_kwargs={"temperature": 0.5})
    spec = trainer._distillation_spec()
    assert spec.loss_temperature == 1.0 and spec.sampling.temperature == 0.5


@pytest.mark.parametrize("kind", ["Server", "Async"])
def test_teacher_servers_score_the_training_loop(tmp_path, monkeypatch, kind):
    from unsloth_zoo.mlx import trainer as T, utils
    asked, updates, scored, sizes = [], [], lambda ids, start: len(ids) - start, [9, 2, 7, 3, 8, 4]
    server = SimpleNamespace(
        base_url="http://a", ranked_logprobs=lambda ids, start, *_: [[(3, -0.5)]] * scored(ids, start),
        sequence_logprobs=lambda rows, starts, *_: asked.append(list(map(len, rows))) or [
            ([[-0.5]] * n, [[3]] * n, [-1.0] * n) for n in map(scored, rows, starts)])
    monkeypatch.setattr(distill, "TeacherServer", lambda *_, **__: server)
    monkeypatch.setattr(distill, "make_gkd_on_policy_sampler", lambda *_, **__: lambda batch, visit: (batch, True))
    options = {"Server": {"teacher_model_server_url": "http://a", "loss_top_k": 1, "per_device_train_batch_size": 2, "max_steps": 3},
               "Async": {"token_budget": 6, "per_device_train_batch_size": 1, "max_steps": 6}}[kind]
    config = getattr(T, f"MLX{kind}DistillationConfig")(
        output_dir=str(tmp_path), beta=0.0, gradient_accumulation_steps=1, seed=3, save_steps=0, report_to="none", **options)
    trainer = getattr(T, f"MLX{kind}DistillationTrainer")(
        _Table(300, 1), _tokenizer("a", 260), [{"prompt": "a" * n} for n in sizes], args=config,
        callbacks=[SimpleNamespace(on_optimizer_step=lambda *_, **__: updates.append(1))])
    trainer.train()
    if kind == "Server":
        drawn = [sizes[i] + 1 for i in utils._length_grouped_permutation(6, 3)]
        assert asked == [drawn[:2], drawn[2:4], drawn[4:]] and len(updates) == 3
    else:
        assert trainer.state.global_step == 6 and len(updates) == 3


def _image(color):
    return Image.new("RGB", (8, 8), color)


def test_vision_distillation_labels_follow_drawn_rows():
    from unsloth_zoo.mlx.trainer import _vision_distillation_batch, _vision_distillation_rows

    tokenizer = _tokenizer("the cat sat", 280)
    prompts = SimpleNamespace(
        tokenizer=tokenizer, processor=None, render=lambda row, prompt, *answer: ("abc", "the cat sat") if answer else "xyz",
        encode=lambda text, media, *_: SimpleNamespace(ids=(1, 2, 3), images=(), text=text),
        batch=lambda ids, lengths, rows: [r.text for r in rows])
    trainer = SimpleNamespace(_image_prompts=prompts, _row_notes=distill.RowNotes())
    turns = [{"role": "user", "content": "the"}, {"role": "assistant", "content": "cat"}]
    data = [{"messages": turns}, {"messages": turns[:1]}]
    rows = _vision_distillation_rows(trainer, data, SimpleNamespace(streaming=False), 32)
    assert len(rows[0]["input_ids"]) > len(rows[1]["input_ids"]) == 4
    for order in ((0, 1), (1, 0)):
        lengths = [len(rows[i]["input_ids"]) for i in order]
        def pad(key, fill):
            return mx.array([rows[i][key] + [fill] * (max(lengths) - len(rows[i][key])) for i in order])
        batch = pad("input_ids", 0), mx.array([[0, n] for n in lengths]), pad("labels", -100)
        restored, _, inputs = _vision_distillation_batch(trainer, batch, 0, None, None)
        assert inputs == [("abc", "xyz")[i] for i in order]
        assert restored[2][order.index(0), 3:].tolist() == rows[0]["input_ids"][3:]
        assert set(restored[2][order.index(1)].tolist()) == {-100}
        assert _vision_distillation_batch(trainer, batch, 0, None, _Table(8, 2))[2] is None
        plain = _vision_distillation_batch(trainer, restored, 0, None, None)
        assert plain[0] is restored and plain[2] is None
        trainer._one_modality = True  # text after an image must not keep its weights
        assert _vision_distillation_batch(trainer, restored, 0, None, None)[2] == ["", ""]
        del trainer._one_modality
        trainer._vlm_response_mask_fn = lambda rows: {"labels": [[-100] * 4 + ids[4:] for ids in rows["input_ids"]]}
        for source in (batch, restored):
            kept = np.array(_vision_distillation_batch(trainer, source, 0, None, None)[0][2])
            assert (kept[:, :4] == -100).all() and kept[order.index(0), 4:].tolist() == rows[0]["input_ids"][4:]
        whole = _vision_distillation_batch(trainer, (*batch[:2], None), 0, None, None)[0][2]
        assert [[i for i in row if i != -100] for row in whole.tolist()] == [rows[i]["input_ids"][4:] for i in order]
        del trainer._vlm_response_mask_fn
    chat = {"conversations": [{"from": "user", "value": [{"type": "image", "image": _image("red")}]}, {"from": "assistant", "value": "cat"}]}
    assert _vision_distillation_rows(trainer, [chat], SimpleNamespace(streaming=False), 32, plain=lambda row: None)[0]
    assert _vision_distillation_rows(trainer, ["the cat"], SimpleNamespace(streaming=False), 32, plain=str.upper) == ["THE CAT"]


def _tool_loop(monkeypatch, tools, closes=True, **options):
    import sys

    def parse(_tokenizer, ids, prefix, tools):
        text = "".join(map(chr, ids))
        call = {"type": "function", "function": {"name": text[1:-1], "arguments": {}}}
        return {"tool_calls": [call]} if text[0] == "!" else {}

    monkeypatch.setitem(sys.modules, "trl.chat_template_utils", SimpleNamespace(
        add_response_schema=lambda t: t, get_training_chat_template=None, parse_response=parse,
        is_chat_template_prefix_preserving=lambda t: True, supports_tool_calling=lambda t: True))

    def render(messages, add_generation_prompt, tokenize, **_):
        text = "".join(f"{m['role'][0]}{m['content']}" + "$\n" * (closes or "tool_calls" not in m) for m in messages)
        text += "a" * add_generation_prompt
        return [ord(c) for c in text] if tokenize else text

    tokenizer = SimpleNamespace(eos_token_id=ord("$"), response_template="", apply_chat_template=render,
                                encode=lambda text, **_: [ord(c) for c in text],
                                decode=lambda ids: "".join(map(chr, ids)))
    return ToolLoop(tokenizer, tools, **{"max_completion_length": 40, **options})


def test_tool_results_extend_a_completion_and_are_not_trained_on(monkeypatch):
    def add():
        return 3

    loop, asked = _tool_loop(monkeypatch, [add]), []
    answers = iter(["!gone$", "yes$"])

    def generate(rows, budgets, turn):
        asked.append((dict(budgets), turn))
        return {row: [ord(c) for c in next(answers)] for row in rows}

    text = lambda s: [ord(c) for c in s]  # noqa: E731
    completions, masks = loop.run({0: text("P"), 1: text("Q")}, {0: text("!add$"), 1: text("ok$")}, generate, 99)
    result, missing = "\nt3$\na", "\nt{'error': 'Tool gone not found.'}$\na"
    room = 40 - len("!add$" + result)
    assert "".join(map(chr, completions[1])) == "ok$" and masks[1] == [1] * 3
    assert "".join(map(chr, completions[0])) == "!add$" + result + "!gone$"
    assert masks[0] == [1] * 5 + [0] * len(result) + [1] * 6 and asked == [({0: room}, 1)]
    assert (loop.calls, loop.failures) == (2, 1)
    loop, answers = _tool_loop(monkeypatch, [add], max_completion_length=99), iter(["!gone$", "yes$"])
    completions, _ = loop.run({0: text("P")}, {0: text("!add$")}, generate, 99)
    assert "".join(map(chr, completions[0])) == "!add$" + result + "!gone$" + missing + "yes$"
    capped = _tool_loop(monkeypatch, [add], max_iterations=0).run({0: text("P")}, {0: text("!add$")}, None, 99)
    assert capped[0] == {0: text("!add$")}


@pytest.mark.parametrize("closes, suffix", [(True, "\nt3$\na"), (False, "t3$\na")])
def test_a_tool_result_follows_the_call_itself(monkeypatch, closes, suffix):
    def add():
        return 3

    loop = _tool_loop(monkeypatch, [add], closes=closes)
    ids, _ = loop._suffix([{"role": "tool", "name": "add", "content": "3"}], [])
    assert "".join(map(chr, ids)) == suffix
    ran, _ = loop.run({0: [1]}, {0: list(map(ord, "!add" + suffix[0]))}, lambda *_: {0: []}, 99)
    assert "".join(map(chr, ran[0])) == "!add" + suffix
    loop._named["cities"] = lambda: ["Rome", "Oslo"]
    reply = loop._message({"id": "cities001", "type": "function", "function": {"name": "cities", "arguments": {}}})
    assert isinstance(reply["content"], str)
    render = loop.tokenizer.apply_chat_template
    def checked(turns, **options):
        names = {call["id"]: call["function"]["name"] for call in turns[1]["tool_calls"]}
        assert names["cities001"] == "cities"
        assert [names[m["tool_call_id"]] for m in turns[2:]] == [m["name"] for m in turns[2:]]
        return render(turns, **options)
    loop.tokenizer.apply_chat_template = checked
    loop._suffix([reply, {"role": "tool", "name": "add", "content": "3"}], [])


def test_a_tools_image_joins_its_row_before_the_next_sample(monkeypatch):
    import base64, io

    _image("red").save(data := io.BytesIO(), "PNG")
    link = {"url": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()}
    loop, text = _tool_loop(monkeypatch, [lambda: [{"type": "image", "image": _image("blue")}, {"type": "image_url", "image_url": link}]], max_completion_length=999), "!<lambda>$"
    loop.vision = SimpleNamespace(processor=None, encode=lambda text, images: SimpleNamespace(ids=[ord(c) for c in text]),
                                  extended=lambda prompt, ids, text, shown: (*prompt, *shown))
    images, seen, rows = {0: ("old",)}, [], ({0: [ord("P")]}, {0: [ord(c) for c in text]})
    loop.run(*rows, lambda *_: seen.append(images[0]) or {0: [ord("$")]}, 9999, images)
    assert [seen[0][0], *(item.convert("RGB").getpixel((0, 0)) for item in seen[0][1:])] == ["old", (0, 0, 255), (255, 0, 0)]
    names, _ = _tool_loop(monkeypatch, [lambda: ["Rome", "Oslo"]], max_completion_length=200).run(*rows, lambda *_: {0: []}, 999)
    assert "t['Rome', 'Oslo']" in "".join(map(chr, names[0]))
    for kind, match in (("image", "takes a vision student"), ("image_url", "takes a vision student"), ("input_audio", "audio or video")):
        loop._named["<lambda>"] = lambda kind=kind: [{"type": kind, "image": "new"}]
        with pytest.raises(ValueError, match=match):
            loop.run(*rows, None, 999)


def test_tool_clip_reaches_the_next_turn(monkeypatch):
    frames = np.ones((4, 32, 32, 3), dtype=np.uint8)
    clip = distill._AudioClip(np.ones(16), 16000)
    from unsloth_zoo.mlx import preference
    monkeypatch.setattr(preference, "_extract_vlm_audio", lambda row, *a:
                        [clip] if row["prompt"][0]["content"][0]["type"] == "audio" else [])
    for kind, data in (("audio", clip), ("video", frames)):
        loop = _tool_loop(monkeypatch, [lambda: [{"type": kind, kind: data}]], max_completion_length=200)
        seen = []
        loop.vision = SimpleNamespace(processor=SimpleNamespace(), extended=lambda p, ids, text, shown: shown)
        loop._suffix = lambda messages, shown: ([9], "suffix")
        images = {0: ()}
        loop.run({0: [1]}, {0: list(map(ord, "!<lambda>$"))}, lambda *_: seen.append(images[0]) or {0: []}, 999, images)
        assert len(seen[0]) == 1 and np.array_equal(np.asarray(seen[0][0]), data)
    prompts = distill.ImagePrompts(None, {"audio_token_id": 7})
    first = distill.ImagePrompt((1,), "p", (clip,), {"token_type_ids": np.array([[0, 0, 2]])})
    later = prompts.extended(first, [1, 3, 7, 5])
    assert later.inputs["token_type_ids"].tolist() == [[0, 0, 2, 0]]


def test_tools_read_the_chat_template_of_a_processor(monkeypatch):
    from unsloth_zoo.mlx.trainer import MLXDistillationConfig, MLXDistillationTrainer

    seen = []
    monkeypatch.setattr("unsloth_zoo.mlx.distill.ToolLoop", lambda tokenizer, *_: seen.append(tokenizer.chat_template) or 1 / 0)
    own = {"args": MLXDistillationConfig(output_dir="o", chat_template="{{ 'own' }}")}
    for given, options in (("T", {}), (None, {"processor": SimpleNamespace(chat_template="T")}), ("T", own)):
        tokenizer = _tokenizer("ab", 260)
        tokenizer.chat_template = None
        with pytest.raises(ZeroDivisionError):
            MLXDistillationTrainer(None, SimpleNamespace(tokenizer=tokenizer, chat_template=given), tools=[print], **options)
    assert seen == ["T", "T", "{{ 'own' }}"]


def test_async_tools_are_refused(monkeypatch):
    async def look():
        pass

    with pytest.raises(ValueError, match="Async tools"):
        _tool_loop(monkeypatch, [look])


def test_image_prompts_keep_their_token_marks_over_a_longer_row(monkeypatch):
    prompts = ImagePrompts(SimpleNamespace(tokenizer=lambda: None), {"image_token_id": 9, "vision_start_token_id": 8})
    nested = {"thinker_config": {"image_token_index": -200, "audio_token_id": 7, "video_token_id": 8}}
    assert set(ImagePrompts(None, nested).unsampled()) == {7, 8}
    marks, pixels, rendered = np.array([[0, 1, 1]]), np.ones((2, 3)), []
    tiles = np.array([0, 1, 1]).reshape(1, 3, 1, 1)
    prompt = ImagePrompt((5, 9, 9), "x", ("image",), {"token_type_ids": marks, "pixel_values": pixels, "cross_attention_mask": tiles})
    longer = prompts.extended(prompt, [5, 9, 9, 6, 9, 7])
    assert longer.inputs["cross_attention_mask"].ravel().tolist() == [0, 1, 1, 1, 1, 1]
    assert longer.inputs["token_type_ids"].tolist() == [[0, 1, 1, 0, 1, 0]] and longer.inputs["pixel_values"] is pixels
    prompts.tokenizer = SimpleNamespace(encode=lambda text, **_: [int(c) for c in text])
    monkeypatch.setattr("unsloth_zoo.mlx.distill._encode_grpo_text", lambda _, text, images, __: (tuple(map(int, text)), text, images, {}))
    assert prompts.encode("59", ("image",)).ids == (5, 9) and prompts.unsampled() == [8, 9]
    with pytest.raises(ValueError, match="no image token"):
        prompts.encode("56", ("image",))
    monkeypatch.setattr(prompts, "encode", lambda text, images: ImagePrompt((), text, images, {"pixel_values": len(images)}))
    assert prompts.extended(prompt, [5, 9, 9, 6, 9, 7], "y", ("new",)) == ((5, 9, 9), "xy", ("image", "new"), {"pixel_values": 2})
    for placed in ("cross_attention_mask", "audio_bounds"):
        monkeypatch.setattr(prompts, "encode", lambda text, images: ImagePrompt((), text, images, {placed: tiles}))
        with pytest.raises(NotImplementedError, match="only return text"):
            prompts.extended(prompt, [5, 9, 9, 6, 9, 7], "y", ("new",))
    old, new, more = (Image.new("RGB", (8, 8), color) for color in ("red", "green", "blue"))
    seen = [{"role": "tool", "content": [{"type": "image", "image": old}]}, {"role": "user", "content": "now"}]
    assert row_images({"prompt": seen, "images": [new, more]}) == (old, new, more) and row_images({"prompt": seen}) == (old,)
    monkeypatch.setattr("unsloth_zoo.mlx.distill._chat_template", lambda _, turns, **options: rendered.append((turns, options["kwargs"])) or "")
    row = {"prompt": seen, "images": [new, more], "chat_template_kwargs": {"enable_thinking": False}}
    assert prompts.render(row, seen) == "" and prompts.render(row, seen, [{"role": "assistant", "content": "ok"}]) == ("", "")
    assert [options for _, options in rendered] == [{"enable_thinking": False}] * 3
    assert [part["type"] for turn in rendered[0][0] for part in turn["content"]] == ["image", "image", "image", "text"]
    for images, match in (([new, more], "bare image"), ([], "marks more")):
        with pytest.raises(ValueError, match=match):
            row_images({"prompt": [{"role": "user", "content": [{"type": "image"}]}], "images": images})
    assert row_images({"prompt": "text"}) == () and row_images({"prompt": "text", "image": "one", "images": []}) == ("one",)
    model = lambda kind, **more: SimpleNamespace(config={"model_type": kind}, **more)  # noqa: E731
    for teacher, match in ((model("a"), "both student and teacher"), (model("b", _is_vlm_model=True), "cannot read the images")):
        with pytest.raises(ValueError, match=match):
            check_vision_teacher(model("a", _is_vlm_model=True), teacher)
    check_vision_teacher(model("a", _is_vlm_model=True), model("a_moe", _is_vlm_model=True))
    (trainer := object.__new__(MLXDistillationTrainer)).__dict__.update(model=model("a", _is_vlm_model=True), _image_prompts=prompts)
    with pytest.raises(ValueError, match="both student and teacher"):
        trainer._vision_batch(model("a"), (None, None), [prompt])
    own, given = SimpleNamespace(image_processor=1, tokenizer=lambda: None, chat_template="t"), lambda: None
    student = SimpleNamespace(_processor=own, _config={"model_type": "phi4mm"}, _base_weights={"w": 1})
    _, used = trainer._take_processor(student, None, SimpleNamespace(vlm_chat_template=None, compile_mode="auto", image_size=64), given)
    assert used is own and trainer._image_prompts.processor is own and trainer._image_prompts.image_size == 64


def test_hidden_state_scoring_keeps_qwen3s_deepstack_features_in_eval_mode():
    from mlx_vlm.models.base import InputEmbeddingsFeatures
    from unsloth_zoo.mlx import compile as mc, utils

    seen, levels = mx.array([[False, True, True]]), [mx.ones((2, 4)), mx.zeros((2, 4))]
    embed = mc._qwen3_batch_embedding_adapter(lambda *_, **__: InputEmbeddingsFeatures(mx.zeros((1, 3, 4)), None, seen, levels))
    features = embed(SimpleNamespace(training=False))
    assert utils._unpack_embed_result(features, None)[1]["deepstack_visual_embeds"] is levels
    assert features.to_dict()["deepstack_visual_embeds"] is None  # generation prompts carry the compact state instead


def test_a_vision_students_plain_prompt_keeps_its_bos():
    tokenizer = SimpleNamespace(bos_token="^", decode=lambda ids, **_: "^" * len(ids), encode=lambda text, add_special_tokens:
                                [ord("^")] * add_special_tokens + [ord(c) for c in (text.upper() if "^" in text else text)])
    vars(trainer := object.__new__(MLXDistillationTrainer)).update(_tool_loop=None, _row_notes=distill.RowNotes(), _image_prompts=ImagePrompts(SimpleNamespace(tokenizer=tokenizer), {}))
    trainer._image_prompts.tokenizer = tokenizer
    (row,) = trainer._distillation_dataset([{"prompt": "ab"}], None, SimpleNamespace(max_seq_length=9, max_completion_length=2, streaming=False))
    assert row["input_ids"][:-1] == [ord(c) for c in "^ab"]
    assert trainer._image_prompts.plain("ab", ()).text == trainer._image_prompts.plain("^ab", ()).text == "^ab"


def test_streamed_image_rows_without_room_are_not_held():
    vars(trainer := object.__new__(MLXDistillationTrainer)).update(_tool_loop=None, _row_notes=distill.RowNotes())
    trainer._image_prompts = SimpleNamespace(render=lambda row, prompt: prompt, plain=lambda text, images: SimpleNamespace(ids=text, text=text))
    with pytest.warns(UserWarning, match="streamed prompt"):
        list(trainer._distillation_dataset(iter([{"prompt": "abcd"}, {"prompt": "abc"}]), None, SimpleNamespace(max_seq_length=4, streaming=True)))
    assert [note[0] for note, *_ in trainer._row_notes._notes.values()] == ["abc"]
    trainer._skip_batch(iter([(None, None, mx.array([[-100, 1]]))]))
    trainer._skip_batch(iter([(None, None, None)]))
    assert not trainer._row_notes._notes
    (row,) = trainer._distillation_dataset(iter([{"prompt": "abc"}]), None, SimpleNamespace(max_seq_length=4, streaming=False))
    for _ in range(2):
        assert trainer._row_notes.drop([row["labels"]])[0][0] == "abc"


def test_distillation_media_stays_with_its_row(monkeypatch):
    from unsloth_zoo.mlx import distill as vision, grpo
    from unsloth_zoo.mlx.preference import _media_inputs

    clip = vision._AudioClip(np.ones(16), 16000)
    frames = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    monkeypatch.setattr("unsloth_zoo.mlx.preference._extract_vlm_audio", lambda row, *a: [clip] if "audio" in row else [])
    video = {"prompt": [{"role": "user", "content": [{"type": "video", "video": frames, "fps": 2}]}]}
    audio = {"prompt": [{"role": "user", "content": [{"type": "audio"}]}], "audio": clip}
    for unused in ({"pixel_values": 1}, {"messages": audio["prompt"]}):
        with pytest.raises(ValueError, match="not read there"):
            vision.row_images({**video, **unused}, SimpleNamespace())
    for rates in ((4, None), (None, 4)):
        parts = [{"type": "video", "video": frames, "fps": fps} for fps in rates]
        clips = vision.row_images({"prompt": [{"role": "user", "content": parts}]}, SimpleNamespace(fps=2))
        assert [clip.fps for clip in clips] == [fps or 2 for fps in rates]
    rows = [vision.row_images(row, SimpleNamespace()) for row in (video, audio)]
    fields = _media_inputs(rows)
    assert fields["all_images"] == [[], []] and not fields["all_videos"][1]
    assert np.array_equal(fields["all_videos"][0][0], frames)
    ids, timing = np.array([[2, 3]]), "_unsloth_second_per_grid_ts"

    def inputs(*args, **kwargs):
        if len(args[1]) == 2:
            assert kwargs["all_audio"] == [[], [clip]]
            raise RuntimeError("both rows")
        return {"input_ids": ids, timing: (0.5,)}

    monkeypatch.setattr("unsloth_zoo.mlx.preference._processor_vlm_inputs", inputs)
    with pytest.raises(RuntimeError, match="both rows"):
        grpo._prompt_inputs(None, ["video", "audio"], rows)
    assert grpo._encode_grpo_text(None, "video", rows[0], None)[3]["second_per_grid_ts"].tolist() == [0.5]
    monkeypatch.setattr("unsloth_zoo.mlx.preference._prepare_vlm_batch_for_compile", lambda batch, _, **kw: batch)
    assert grpo._grpo_vision_batch(None, {}, ids, np.array([[2, 2]]), [("video", rows[0])])[timing] == (0.5,)


def test_distillation_slots():
    prompt = [{"role": "user", "content": [{"image": "old"}]}]
    assert _trl_multimodal_messages(prompt, 1) == prompt
    slot = {"type": "image", "resized_height": 112, "resized_width": 112}
    bare = {"prompt": [{"role": "user", "content": [slot]}], "image": Image.new("RGB", (56, 56))}
    assert row_images(bare)[0].size == (112, 112)
    turns = [{"role": "user", "content": "look"}, {"role": "tool", "content": [{"type": "image"}]}]
    bound = place_column_images({"messages": turns, "images": ["user", "tool"]})
    assert [t["content"][0]["image"] for t in bound["messages"]] == ["user", "tool"]
    for kind in ("image", "video"):
        shape = (8, 8, 3) if kind == "image" else (4, 3, 8, 8)
        items = [np.full(shape, n, np.uint8) for n in (1, 2, 3)]
        if kind == "image":
            items = list(map(Image.fromarray, items))
        slots = [{"type": kind, kind: items[0]}, {"type": kind}]
        for role, order in (("assistant", slots), ("assistant", slots[::-1]), ("tool", slots)):
            for column in (items[1:], items[1:2], items):
                turns = [{"role": role, "content": order}, {"role": "user", "content": "what?"}]
                row = {"prompt": turns, "completion": "a", kind + "s": tuple(column) if kind == "image" else column}
                if len(column) == 3:
                    with pytest.raises(ValueError, match=kind):
                        row_images(row, SimpleNamespace())
                    continue
                want = [2, 3] if len(column) == 2 else [1, 2] if order is slots else [2, 1]
                assert [np.asarray(x).flat[0] for x in row_images(row, SimpleNamespace())] == want
                parts = place_column_images(row)["prompt"][0]["content"]
                assert [np.asarray(x[kind]).flat[0] for x in parts] == want


def test_distillation_preserves_both_media():
    for color, value in (("red", 1), ("blue", 1), ("red", 2)):
        image = Image.new("RGB", (32, 32), color)
        frames = np.full((4, 32, 32, 3), value, dtype=np.uint8)
        parts = [{"type": "video", "video": frames}, {"type": "image", "image": image}]
        row = {"prompt": [{"role": "user", "content": parts}]}
        still, clip = row_images(row, SimpleNamespace(model_type="gemma4"))
        assert np.array_equal(still, image) and np.array_equal(clip.frames, frames)
        earlier = {"role": "tool", "content": [parts[1]]}
        later = Image.new("RGB", (32, 32), "green")
        both = {"prompt": [earlier, {"role": "user", "content": parts[:1]}], "images": [later]}
        assert row_images(both, SimpleNamespace(model_type="gemma4"))[:2] == (image, later)
        both["prompt"][1]["content"].append({"type": "text", "text": "<image>"})
        assert row_images(both, SimpleNamespace(model_type="gemma4"))[:2] == (image, later)
        with pytest.raises(ValueError, match="cannot encode both"):
            row_images(row, SimpleNamespace(model_type="phi4mm"))


@pytest.mark.parametrize("family", ["gemma4", "gemma4_unified"])
def test_gemma4_checks_each_image_count_before_expansion(family):
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs

    processor = SimpleNamespace(image_token="<i>", model_type=family)
    for n in (1, 2):
        with pytest.raises(ValueError, match="row 1 .*image markers"):
            _processor_vlm_inputs(processor, ["ok", "<i>" * n, "<i>" * (3 - n)], [[], [1] * (3 - n), [2] * n], None)


def test_image_prompts_carry_earlier_tool_turns():
    call = {"role": "assistant", "tool_calls": [{"function": {"name": "look", "arguments": {}}}]}
    turns = _trl_multimodal_messages([{"role": "user", "content": "see"}, call, {"role": "tool", "content": "a cat"}], 1)
    assert turns[0]["content"] == [{"type": "image"}, {"type": "text", "text": "see"}]
    assert turns[1] == call and turns[2] == {"role": "tool", "content": [{"type": "text", "text": "a cat"}]}


def test_collated_distillation_places_column_images():
    turns = [{"role": "system", "content": "ask"}, {"role": "user", "content": "describe"}]
    for key in ("messages", "prompt", "conversations"):
        extra = {"completion": "answer"} if key == "prompt" else {"prompt": turns[:1]}
        for order in (["left", "right"], ["right", "left"]):
            row = place_column_images({**extra, key: turns, "images": order})
            assert row[key][0] == turns[0] and "images" not in row
            assert [p["image"] for p in row[key][1]["content"][:-1]] == order
            assert turns[1]["content"] == "describe"
    literal = {"messages": [{"role": "user", "content": "<|image_pad|> describe"}], "image": "x"}
    assert place_column_images(literal, SimpleNamespace(image_token="<|image_pad|>")) is literal
    bare = {"messages": [{"role": "user", "content": [{"image": None, "text": "describe"}]}], "images": [None]}
    assert place_column_images(bare) is bare
    single = {"messages": turns, "image": ["red", None]}
    assert place_column_images(single)["messages"][1]["content"][:-1] == [{"type": "image", "image": "red"}]
    tool = {"role": "tool", "content": [{"type": "image", "image": "previous"}]}
    mixed = place_column_images({"prompt": [tool, turns[1]], "completion": "ok", "images": ["new", None]})
    assert [turn["content"][0]["image"] for turn in mixed["prompt"]] == ["previous", "new"]
    slots = [{"role": role, "content": [{"type": "image"}]} for role in ("user", "tool")]
    bound = place_column_images({"messages": slots, "images": ["a", "b"]})
    assert [turn["content"][0]["image"] for turn in bound["messages"]] == ["a", "b"]
    held = place_column_images({"messages": [turns[1], slots[1]], "image": "tool"})
    assert held["messages"][1]["content"][0]["image"] == "tool"
    empty = place_column_images({"messages": [{"role": "user", "content": None}], "image": "x"})
    assert empty["messages"][0]["content"][0]["image"] == "x"


@pytest.fixture(scope="module")
def tiny_vision():
    huggingface_hub = pytest.importorskip("huggingface_hub")
    pytest.importorskip("mlx_vlm")
    try:
        return huggingface_hub.snapshot_download("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration")
    except Exception as error:
        pytest.skip(reason=f"the tiny model cannot be downloaded: {error}")


def test_a_vision_teacher_given_as_a_path_keeps_the_random_state(tiny_vision):
    mx.random.seed(5)
    want = mx.random.uniform(shape=(4,))
    mx.random.seed(5)
    teacher, processor = distill.load_teacher(tiny_vision, vision=True)
    assert mx.array_equal(mx.random.uniform(shape=(4,)), want).item()
    assert teacher.vision_tower is not None and hasattr(processor, "image_processor")


@pytest.mark.parametrize("kind", ["sft", "gkd", "gkd_sampled", "tools", "grpo"])
def test_a_vision_student_distills_what_its_images_show(tiny_vision, tmp_path, monkeypatch, kind):
    from mlx.utils import tree_flatten, tree_unflatten
    from unsloth_zoo.mlx import trainer as T
    from unsloth_zoo.mlx.loader import FastMLXModel

    if kind == "tools":
        pytest.importorskip("trl", minversion="1.18", reason="tools need TRL's parsers")
    encoded, encode = [], ImagePrompts.encode
    monkeypatch.setattr(ImagePrompts, "encode", lambda self, *a: encoded.append(len(a) < 3 or a[2] is None) or encode(self, *a))

    def look():
        """Look again."""
        return [{"type": "image", "image": _image("green").resize((64, 64))}, {"type": "text", "text": "seen"}]

    def losses(color):
        model, processor = FastMLXModel.from_pretrained(tiny_vision, load_in_4bit=False, text_only=False)
        model = FastMLXModel.get_peft_model(model, r=4, target_modules=["q_proj", "v_proj"], random_state=0)
        mx.random.seed(1)
        model.update(tree_unflatten([(name, 0.05 * mx.random.normal(value.shape)) for name, value in
                                     tree_flatten(model.trainable_parameters()) if name.endswith("lora_b")]))
        parts = [{"type": "image", "image": _image(color).resize((64, 64))}, {"type": "text", "text": "What is it?"}]
        turns = [{"role": "user", "content": parts}, {"role": "assistant", "content": [{"type": "text", "text": "A cat."}]}]
        options = dict(output_dir=str(tmp_path), per_device_train_batch_size=1, gradient_accumulation_steps=1, max_steps=2,
                       logging_steps=1, max_seq_length=512, learning_rate=1e-2, save_steps=0, report_to="none")
        if kind == "sft":
            trainer = T.MLXTrainer(model, processor, [{"messages": turns}], processor=processor, args=T.MLXTrainingConfig(
                teacher_model_name_or_path="base", **options))
        elif kind == "grpo":
            trainer = T.MLXGRPOTrainer(model, processor, [{"prompt": turns[:1]}], args=T.MLXGRPOConfig(
                unsloth_distillation_coef=1.0, num_generations=2, max_completion_length=4, **{**options, "per_device_train_batch_size": 2}))
        elif kind == "tools":
            call = {"type": "function", "function": {"name": "look", "arguments": {}}}
            monkeypatch.setattr(ToolLoop, "_tool_calls", lambda self, prompt, ids: [call] if ids else None)
            trainer = T.MLXDistillationTrainer(
                model, processor, [{"prompt": turns[:1]}], tools=[look], teacher_model="base",
                args=T.MLXDistillationConfig(max_completion_length=200, max_tool_calling_iterations=1, **options))
            run = trainer._tool_loop.run
            trainer._tool_loop.run = lambda prompts, written, *a: run(prompts, {row: ids[:4] for row, ids in written.items()}, *a)
        else:
            trainer = T.MLXGKDTrainer(model, processor, [{"messages": turns}], teacher_model=tiny_vision, args=T.MLXGKDConfig(
                lmbda=float(kind == "gkd_sampled"), max_new_tokens=4, **options))
        encoded.clear()
        before = {name: mx.array(value) for name, value in tree_flatten(model.trainable_parameters())}
        trainer.train()
        assert any(not mx.array_equal(before[name], value).item() for name, value in tree_flatten(model.trainable_parameters()))
        if kind == "tools":
            logged = [entry["tools/call_frequency"] for entry in trainer.state.log_history if "tools/call_frequency" in entry]
            assert logged == [1.0, 1.0] and trainer._tool_loop.failures == 0
        if kind.startswith("gkd"):
            assert encoded == [kind == "gkd_sampled"] * 2
        return [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]

    red, blue = losses("red"), losses("blue")
    assert len(red) == 2 and np.isfinite([red, blue]).all() and red[0] != blue[0]
