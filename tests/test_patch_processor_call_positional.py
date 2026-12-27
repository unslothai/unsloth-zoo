# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import base64
import io

import pytest

from unsloth_zoo.tokenizer_utils import patch_processor_call


class _Base:
    image_processor = object()

    def apply_chat_template(self, conversation, tokenize = False, add_generation_prompt = False):
        return "|".join(m["content"] for m in conversation) + ("<gen>" if add_generation_prompt else "")


class _TextFirst(_Base):
    def __call__(self, text = None, images = None, videos = None, audio = None, **kwargs):
        return {"text": text, "images": images, "videos": videos, "audio": audio}


class _ImagesFirst(_Base):
    def __call__(self, images = None, text = None, videos = None, audio = None, **kwargs):
        return {"text": text, "images": images, "videos": videos, "audio": audio}


CONVERSATION = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("cls", [_TextFirst, _ImagesFirst])
def test_positional_args_keep_processor_order(cls):
    processor = patch_processor_call(cls())
    args = ("hello", "img", "vid") if cls is _TextFirst else ("img", "hello", "vid")
    assert processor(*args) == {"text": "hello", "images": "img", "videos": "vid", "audio": None}


@pytest.mark.parametrize("cls", [_TextFirst, _ImagesFirst])
def test_conversation_is_templated_positional_and_keyword(cls):
    processor = patch_processor_call(cls())
    positional = (CONVERSATION,) if cls is _TextFirst else (None, CONVERSATION)
    assert processor(*positional)["text"] == "hi<gen>"
    assert processor(text = CONVERSATION, add_generation_prompt = False)["text"] == "hi"



PROMPT = "Below is an instruction that describes a task.\n\n### Instruction:\nContinue the sequence.\n\n### Response:\n"


def _as_text(text):
    return {"text": text, "images": None, "videos": None, "audio": None}


def _as_images(images):
    return {"text": None, "images": images, "videos": None, "audio": None}


@pytest.mark.parametrize("text", [[PROMPT], [PROMPT, "Hi"], (PROMPT,), PROMPT, "Hello", [""], ""])
def test_plain_text_in_the_images_slot_is_the_text_when_tensors_are_asked_for(text):
    processor = patch_processor_call(_ImagesFirst())
    assert processor(text, return_tensors = "pt") == _as_text(text)
    assert processor(text, None, return_tensors = "np") == _as_text(text)
    assert processor(text, text = None, return_tensors = "pt", padding = True) == _as_text(text)
    assert processor(text) == _as_images(text)
    assert processor(text, add_special_tokens = False, return_tensors = None) == _as_images(text)


def _png_base64():
    Image = pytest.importorskip("PIL.Image")
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buffer, format = "PNG")
    return buffer.getvalue(), base64.b64encode(buffer.getvalue()).decode()


def test_image_sources_stay_images(tmp_path):
    processor = patch_processor_call(_ImagesFirst())
    png, encoded = _png_base64()
    (tmp_path / "picture").write_bytes(png)
    sources = [
        "https://example.com/cat.png",
        "http://example.com/cat",
        "https://example.com/my cat.PNG?width=100",
        str(tmp_path / "picture"),
        "missing_cat.PNG",
        "data:image/png;base64," + encoded,
        encoded,
        base64.encodebytes(png).decode(),
        object(),
    ]
    for source in sources:
        assert processor(source, return_tensors = "pt") == _as_images(source)
        assert processor([source], return_tensors = "pt") == _as_images([source])
    for batch in ([], ["https://example.com/cat.png", "a caption"], ["a caption", object()]):
        assert processor(batch, return_tensors = "pt") == _as_images(batch)


@pytest.mark.parametrize("text", [
    "https://example.com/article Summarize this page.",
    "https://example.com/article\n\nWhat is this about?",
])
def test_prompt_that_opens_with_a_link_is_text(text):
    processor = patch_processor_call(_ImagesFirst())
    assert processor(text, return_tensors = "pt") == _as_text(text)
    assert processor([text], return_tensors = "pt") == _as_text([text])


def test_windows_network_share_is_never_probed(monkeypatch):
    from unsloth_zoo import tokenizer_utils, vision_utils
    monkeypatch.setattr(tokenizer_utils, "_WINDOWS", True)
    monkeypatch.setattr(vision_utils, "_WINDOWS", True)
    probed, isfile = [], tokenizer_utils.os.path.isfile
    monkeypatch.setattr(tokenizer_utils.os.path, "isfile", lambda path: probed.append(path) or isfile(path))
    processor = patch_processor_call(_ImagesFirst())
    for share in ("//host/share/notes.txt", r"\\host\share\my cat.png"):
        assert processor(share, return_tensors = "pt") == _as_images(share)
    comment = "// Write a function that adds two numbers."
    assert processor(comment, return_tensors = "pt") == _as_text(comment)
    assert not [path for path in probed if str(path).startswith(("//", "\\\\"))]
    assert processor(PROMPT, return_tensors = "pt") == _as_text(PROMPT)
    assert PROMPT in probed


def test_plain_text_moves_only_without_text():
    processor = patch_processor_call(_ImagesFirst())
    assert processor(["not an image"], "hello", return_tensors = "pt")["images"] == ["not an image"]
    assert processor(["not an image"], text = "hello", return_tensors = "pt")["images"] == ["not an image"]
    assert processor(["a", "b"], text = CONVERSATION, return_tensors = "pt")["images"] == ["a", "b"]
    assert processor(images = ["not an image"], return_tensors = "pt") == _as_images(["not an image"])


def test_text_first_processors_are_untouched():
    processor = patch_processor_call(_TextFirst())
    assert processor(["hello"], return_tensors = "pt") == _as_text(["hello"])
    assert processor(None, ["not an image"], return_tensors = "pt")["images"] == ["not an image"]
