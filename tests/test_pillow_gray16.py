# SPDX-License-Identifier: AGPL-3.0-only

"""16-bit grayscale scans reach the model with their gray levels, not as a white page."""

import io

import pytest

pytest.importorskip("torch")
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

from unsloth_zoo import vision_utils  # noqa: E402  (installs the patch, as `import unsloth` does)

SCAN = np.linspace(0, 65535, 64 * 64).astype(np.uint16).reshape(64, 64)


def _file(image, kind):
    file = io.BytesIO()
    image.save(file, kind)
    return file.getvalue()


def _convert(image, mode = "RGB", caller = "transformers.image_transforms"):
    return eval("image.convert(mode)", {"__name__": caller, "image": image, "mode": mode})


def _pillow(image, mode = "RGB"):
    return Image.Image.convert.__wrapped__(image, mode)


def _gray(image, mode = "RGB"):
    return np.asarray(_convert(image, mode))[..., 0].astype(int)


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
@pytest.mark.parametrize("kind, order", [("PNG", "<u2"), ("TIFF", "<u2"), ("TIFF", ">u2"), ("PGM", ">u2")])
def test_a_16_bit_scan_looks_like_its_8_bit_copy(kind, order, mode):
    data = b"P5 64 64 65535\n" + SCAN.astype(">u2").tobytes() if kind == "PGM" else _file(Image.fromarray(SCAN.astype(order)), kind)
    scan = Image.open(io.BytesIO(data))
    assert scan.mode.startswith("I")
    assert np.abs(_gray(scan, mode) - (SCAN >> 8)).max() <= 2


def test_a_12_bit_scan_uses_the_full_range():
    assert np.abs(_gray(Image.fromarray(SCAN >> 4)) - (SCAN >> 8)).max() <= 2


def test_a_few_hot_pixels_do_not_darken_the_rest():
    scan = SCAN >> 4
    scan[::25, ::25] = 65535
    assert np.median(np.abs(_gray(Image.fromarray(scan)) - (SCAN >> 8))) <= 1


@pytest.mark.parametrize("missing", [1, 80, 2000])
def test_values_that_fit_8_bits_are_kept(missing):
    small = SCAN >> 9
    small.flat[:missing] = 65535  # "no data": Pillow clips it
    assert np.array_equal(_gray(Image.fromarray(small)), np.minimum(small, 255))


@pytest.mark.parametrize("period", [2, 3, 4])
def test_a_regular_grid_of_hot_pixels_does_not_darken_a_large_picture(period):
    large = np.tile(SCAN >> 9, (32, 32))
    large[::period, ::period * 8] = 60000
    large = Image.fromarray(large)
    assert _convert(large).tobytes() == _pillow(large).tobytes()


def test_no_data_does_not_darken_the_rest():
    scan = SCAN >> 4
    scan[:, :20] = 65535
    assert np.abs(_gray(Image.fromarray(scan)) - (SCAN >> 8))[:, 20:].max() <= 3


@pytest.mark.parametrize("mode", ["I", "I;16", "I;16L", "I;16B", "I;16N"])
def test_every_16_bit_mode_is_scaled(mode):
    if mode == "I":
        scan = Image.fromarray(SCAN.astype(np.int32))
    else:
        scan = Image.frombytes(mode, (64, 64), SCAN.astype({"B": ">u2", "N": "=u2"}.get(mode[-1], "<u2")).tobytes())
    assert np.abs(_gray(scan) - (SCAN >> 8)).max() <= 2


@pytest.mark.parametrize("value", [0, 200, 30000, 65535])
@pytest.mark.parametrize("spot", [False, True])
def test_a_blank_picture_or_one_bright_spot_stays_as_pillow_makes_it(value, spot):
    blank = np.full((64, 64), value, np.uint16)
    if spot and value < 256:
        blank[30:33, 40:43] = 60000
    blank = Image.fromarray(blank)
    assert _convert(blank).tobytes() == _pillow(blank).tobytes()


def test_exactly_5_percent_of_hot_pixels_are_still_clipped():
    scan = np.resize(np.arange(256, dtype = np.uint16), (100, 100))
    scan[:5] = 60000
    scan = Image.fromarray(scan)
    assert _convert(scan).tobytes() == _pillow(scan).tobytes()


def test_a_png_with_its_own_no_data_value_keeps_its_gray_levels():
    small = SCAN >> 9
    small[:, 4:] = 60000
    file = io.BytesIO()
    Image.fromarray(small).save(file, "PNG", transparency = 60000)
    scan = Image.open(io.BytesIO(file.getvalue()))
    assert scan.info["transparency"] == 60000
    for mode in ("RGB", "RGBA"):
        assert _convert(scan, mode).tobytes() == _pillow(scan, mode).tobytes()


@pytest.mark.parametrize("key", [0, 7, 65535])
def test_transparent_pixels_stay_transparent(key):
    pixels = SCAN.copy()
    pixels[5:20, 5:20] = key
    scan = Image.fromarray(pixels)
    scan.info["transparency"] = key
    got = np.asarray(_convert(scan, "RGBA")).astype(int)
    assert np.array_equal(got[..., 3], np.asarray(_pillow(scan, "RGBA"))[..., 3])
    assert np.abs(got[..., 0] - (pixels >> 8)).max() <= 2


@pytest.mark.parametrize("mode", ["L", "1", "P", "I", "F"])
def test_masks_and_other_targets_stay_as_pillow_makes_them(mode):
    scan = Image.fromarray(SCAN)
    assert _convert(scan, mode).tobytes() == _pillow(scan, mode).tobytes()


@pytest.mark.parametrize("source", ["1", "L", "LA", "P", "RGB", "RGBA", "CMYK", "F"])
@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_8_bit_and_float_pictures_stay_as_pillow_makes_them(source, mode):
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 256, (64, 64, 3)).astype(np.uint8))
    picture = Image.fromarray(SCAN.astype(np.float32)) if source == "F" else _pillow(noise, source)
    assert _convert(picture, mode).tobytes() == _pillow(picture, mode).tobytes()


@pytest.mark.parametrize("caller, scaled", [
    ("transformers_modules.org.processing", True), ("mlx_vlm.utils", True), ("trl.data_utils", True),
    ("__main__", True), ("utils.datasets.format_conversion", True), ("core.training.worker", True),
    ("diffusers.image_processor", False), ("core.inference.diffusion_controlnet", False), ("core.inference.image_gallery", False),
    ("core.training.diffusion_h3_image_trainer", False), ("somebody_elses.module", False), ("", False),
])
def test_only_pictures_for_vision_models_are_scaled(caller, scaled, monkeypatch):
    scan = Image.fromarray(SCAN)
    assert (_convert(scan, caller = caller).tobytes() != _pillow(scan).tobytes()) is scaled
    monkeypatch.setenv("UNSLOTH_SCALE_GRAY16", "0")
    assert _convert(scan, caller = caller).tobytes() == _pillow(scan).tobytes()


def test_the_processors_see_the_scan(tmp_path):
    image_utils = pytest.importorskip("transformers.image_utils")
    from transformers.image_transforms import convert_to_rgb

    png = _file(Image.fromarray(SCAN), "PNG")
    (tmp_path / "scan.png").write_bytes(png)
    for image in (
        vision_utils._decode_image({"bytes": png, "path": None}),
        convert_to_rgb(Image.open(io.BytesIO(png))),
        image_utils.load_image(str(tmp_path / "scan.png")),
    ):
        assert image.tobytes() == _convert(Image.fromarray(SCAN)).tobytes()
        assert len(np.unique(np.asarray(image))) == 256


@pytest.mark.parametrize("processor_sizes", [False, True])
def test_an_images_column_is_scaled_before_it_is_shrunk(processor_sizes, monkeypatch):
    from types import SimpleNamespace

    collator = object.__new__(vision_utils.UnslothVisionDataCollator)
    collator._processor_sizes_images = processor_sizes
    collator.image_size, collator.snap_to_patch_size, collator.size_func = 32, False, lambda image: max(image.size)
    collator.processor = SimpleNamespace(image_processor = SimpleNamespace(
        do_resize = True, size = {"height": 32, "width": 32}, resample = Image.Resampling.LANCZOS))
    noisy = Image.fromarray(np.random.default_rng(0).integers(0, 4096, (64, 64)).astype(np.uint16))
    want = _convert(noisy).resize((32, 32), Image.Resampling.LANCZOS)
    seen, = collator._resize_images_inplace([noisy])
    assert seen.tobytes() == want.tobytes()
    monkeypatch.setenv("UNSLOTH_SCALE_GRAY16", "0")
    assert collator._resize_images_inplace([noisy])[0].mode == noisy.mode
