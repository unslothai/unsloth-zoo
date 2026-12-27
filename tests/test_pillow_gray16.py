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


def _gray(image, mode = "RGB"):
    return np.asarray(image.convert(mode))[..., 0].astype(int)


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


@pytest.mark.parametrize("missing", [1, 80])
def test_values_that_fit_8_bits_are_kept(missing):
    small = SCAN >> 9
    small.flat[:missing] = 65535  # "no data", 2% of the picture at most: Pillow clips it
    assert np.array_equal(_gray(Image.fromarray(small)), np.minimum(small, 255))


@pytest.mark.parametrize("mode", ["L", "1", "P", "I", "F"])
def test_masks_and_other_modes_stay_as_pillow_makes_them(mode):
    scan = Image.fromarray(SCAN)
    assert scan.convert(mode).tobytes() == Image.Image.convert.__wrapped__(scan, mode).tobytes()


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
        assert len(np.unique(np.asarray(image))) == 256


@pytest.mark.parametrize("processor_sizes", [False, True])
def test_an_images_column_is_scaled_before_it_is_shrunk(processor_sizes):
    from types import SimpleNamespace

    collator = object.__new__(vision_utils.UnslothVisionDataCollator)
    collator._processor_sizes_images = processor_sizes
    collator.image_size, collator.snap_to_patch_size, collator.size_func = 32, False, lambda image: max(image.size)
    collator.processor = SimpleNamespace(image_processor = SimpleNamespace(
        do_resize = True, size = {"height": 32, "width": 32}, resample = Image.Resampling.LANCZOS))
    noisy = Image.fromarray(np.random.default_rng(0).integers(0, 4096, (64, 64)).astype(np.uint16))
    want = noisy.convert("RGB").resize((32, 32), Image.Resampling.LANCZOS)
    seen, = collator._resize_images_inplace([noisy])
    assert seen.tobytes() == want.tobytes()
