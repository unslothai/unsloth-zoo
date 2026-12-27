# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


from __future__ import annotations

import io
import zlib

import pytest
from PIL import Image, ImageOps

import unsloth_zoo.vision_utils as vu
from unsloth_zoo.vision_utils import UnslothVisionDataCollator


def _collator():
    collator = UnslothVisionDataCollator.__new__(UnslothVisionDataCollator)
    collator.patch_size = 14
    return collator


def test_pil_images_pass_through_untouched():
    image = Image.new("RGB", (32, 32))
    images, videos, _ = _collator()._extract_images_videos_for_example({"images": [image]}, [])
    assert images[0] is image and videos == []


def test_url_images_use_guarded_fetch(monkeypatch):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, format = "PNG")
    fetched = []
    def fake_fetch(url):
        fetched.append(url)
        return io.BytesIO(buf.getvalue())
    monkeypatch.setattr(vu, "fetch_remote_media_bytes", fake_fetch)

    images, _, _ = _collator()._extract_images_videos_for_example(
        {"images": ["https://example.com/a.png"]}, [],
    )
    assert fetched == ["https://example.com/a.png"]
    assert isinstance(images[0], Image.Image)


def test_link_local_url_is_refused(monkeypatch):
    monkeypatch.delenv("UNSLOTH_ALLOW_PRIVATE_URL_FETCH", raising = False)
    with pytest.raises(Exception, match = "Refusing to fetch"):
        _collator()._extract_images_videos_for_example(
            {"images": ["http://169.254.169.254/latest/meta-data/"]}, [],
        )


def test_arrays_and_tensors_pass_through_untouched():
    import numpy as np
    import torch
    array = np.zeros((8, 8, 3), dtype = np.uint8)
    tensor = torch.zeros(3, 8, 8, dtype = torch.uint8)
    images, _, _ = _collator()._extract_images_videos_for_example({"images": [array, tensor]}, [])
    assert images[0] is array and images[1] is tensor


def test_datasets_url_path_dict_uses_guarded_fetch(monkeypatch):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, format = "PNG")
    fetched = []
    def fake_fetch(url):
        fetched.append(url)
        return io.BytesIO(buf.getvalue())
    monkeypatch.setattr(vu, "fetch_remote_media_bytes", fake_fetch)

    images, _, _ = _collator()._extract_images_videos_for_example(
        {"images": [{"bytes": None, "path": "https://example.com/a.png"}]}, [],
    )
    assert fetched == ["https://example.com/a.png"]
    assert isinstance(images[0], Image.Image)


def test_datasets_local_path_dict_loads(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (32, 32)).save(path)
    images, _, _ = _collator()._extract_images_videos_for_example(
        {"images": [{"bytes": None, "path": str(path)}]}, [],
    )
    assert isinstance(images[0], Image.Image)


def test_decoded_entries_are_not_resized():
    source = Image.effect_noise((100, 100), 64).convert("RGB")
    buf = io.BytesIO()
    source.save(buf, format = "PNG")
    images, _, _ = _collator()._extract_images_videos_for_example(
        {"images": [{"bytes": buf.getvalue(), "path": None}]}, [],
    )
    assert images[0].size == (100, 100)
    assert images[0].tobytes() == source.tobytes()


def test_bare_base64_string_decodes():
    import base64
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (1, 2, 3)).save(buf, format = "PNG")
    encoded = base64.b64encode(buf.getvalue()).decode()
    images, _, _ = _collator()._extract_images_videos_for_example({"images": [encoded]}, [])
    assert images[0].size == (16, 16) and images[0].getpixel((0, 0)) == (1, 2, 3)


def test_missing_local_path_still_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        _collator()._extract_images_videos_for_example({"images": ["/no/such/image.png"]}, [])


def _phone_photo(orientation = 6, format = "JPEG"):
    image = Image.effect_noise((20, 10), 64).convert("RGB")
    exif = image.getexif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    image.save(buf, format = format, exif = exif)
    return buf.getvalue()


def _chat_image(image):
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "a"}]}]
    images, _, _ = _collator()._extract_images_videos_for_example({"messages": messages}, messages)
    return images[0]


def _column_image(image):
    images, _, _ = _collator()._extract_images_videos_for_example({"images": [image]}, [])
    return images[0]


def _exif_after_pixels(png, kind):
    start = png.index(b"eXIf") - 4
    end = start + 12 + int.from_bytes(png[start:start + 4], "big")
    exif = png[start + 8:end - 4]
    kind, data = {
        "eXIf": (b"eXIf", exif),
        "text": (b"tEXt", b"Raw profile type exif\0\nexif\n%8d\n%s\n" % (len(exif), exif.hex().encode())),
        "XMP": (b"iTXt", b'XML:com.adobe.xmp\0\0\0\0\0<x tiff:Orientation="%d"/>' % Image.open(io.BytesIO(png)).getexif()[0x0112]),
    }[kind]
    chunk = lambda kind, data: len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")
    camera = Image.Exif()
    camera[0x010F] = "Phone"
    header = chunk(b"eXIf", camera.tobytes()[6:]) if kind == b"iTXt" else b""
    return png[:start] + header + png[end:-12] + chunk(kind, data) + chunk(b"prVt", b"\0" * 2 ** 21) + png[-12:]


@pytest.mark.parametrize("load", [_chat_image, _column_image])
@pytest.mark.parametrize("format", ["JPEG", "PNG", "TIFF", "PNG late eXIf", "PNG late text", "PNG late XMP"])
def test_exif_orientation_matches_datasets_decode(load, format):
    datasets = pytest.importorskip("datasets")
    for orientation in range(1, 9):
        data = _phone_photo(orientation, format.split()[0])
        if "late" in format: data = _exif_after_pixels(data, format.split()[-1])
        expected = datasets.Image().decode_example({"bytes": data, "path": None})
        image = load({"bytes": data, "path": None})
        assert image.size == expected.size == ((10, 20) if orientation > 4 else (20, 10))
        assert image.tobytes() == expected.tobytes()
        assert ImageOps.exif_transpose(image).tobytes() == expected.tobytes()  # not turned twice


def test_a_phone_photo_given_as_a_path_is_upright(tmp_path):
    path = tmp_path / "photo.jpg"
    path.write_bytes(_phone_photo())
    assert _chat_image(str(path)).size == (10, 20)


@pytest.mark.parametrize("format", ["JPEG", "PNG"])
def test_a_picture_that_is_upright_is_not_decoded_early(format):
    image = vu._decode_image(_phone_photo(1, format))
    assert image.tile
    image.load()
    assert image.size == (20, 10)


def test_damaged_exif_does_not_stop_training():
    data = _phone_photo()
    start = data.index(b"Exif\0\0") + 6
    # An XResolution that is text: Pillow's exif_transpose cannot write such tags back.
    tags = b"MM\0*\0\0\0\x08\0\x02" + b"\x01\x12\0\x03\0\0\0\x01\0\x06\0\0" + b"\x01\x1a\0\x02\0\0\0\x03ab\0\0" + b"\0" * 4
    length = int.from_bytes(data[start - 8:start - 6], "big")
    unwritable = data[:start - 8] + (len(tags) + 8).to_bytes(2, "big") + b"Exif\0\0" + tags + data[start - 8 + length:]
    assert _chat_image({"bytes": unwritable}).size == (10, 20)

    from PIL import PngImagePlugin
    info = PngImagePlugin.PngInfo()
    info.add_text("Raw profile type exif", "\nexif\n  4\nzzzz")
    buf = io.BytesIO()
    Image.new("RGB", (20, 10)).save(buf, format = "PNG", pnginfo = info)
    assert _chat_image({"bytes": buf.getvalue()}).size == (20, 10)


def test_line_wrapped_base64_decodes():
    import base64
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, format = "PNG")
    wrapped = base64.encodebytes(buf.getvalue()).decode()
    assert "\n" in wrapped
    images, _, _ = _collator()._extract_images_videos_for_example({"images": [wrapped]}, [])
    assert images[0].size == (64, 64)


def test_none_entries_are_dropped():
    image = Image.new("RGB", (8, 8))
    images, _, _ = _collator()._extract_images_videos_for_example({"images": [None, image, None]}, [])
    assert images == [image]


def test_images_none_falls_back_to_embedded_messages():
    image = Image.new("RGB", (56, 56))
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "a"}]}]
    images, videos, _ = _collator()._extract_images_videos_for_example({"images": None, "messages": messages}, messages)
    assert len(images) == 1 and videos == []


def test_images_none_text_row_has_no_images():
    messages = [{"role": "user", "content": [{"type": "text", "text": "a"}]}]
    images, videos, _ = _collator()._extract_images_videos_for_example({"images": None, "messages": messages}, messages)
    assert images == [] and videos == []
