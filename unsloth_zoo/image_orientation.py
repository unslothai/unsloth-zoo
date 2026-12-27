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

"""Torch-free: Mac installs have no PyTorch."""

_ORIENTATION = 0x0112


def _png_has_late_exif(fp):
    position = fp.tell()
    fp.seek(8)
    while len(header := fp.read(8)) == 8 and header[4:] != b"eXIf":
        fp.seek(int.from_bytes(header[:4], "big") + 4, 1)
    fp.seek(position)
    return header[4:] == b"eXIf"


def turn_upright(image):
    """An opened image file with its EXIF orientation applied, as datasets and load_image do."""
    from PIL import Image

    # Decode only when needed: a row of pictures would otherwise sit in RAM at full size.
    if image.format == "PNG" and "exif" not in image.info and _png_has_late_exif(image.fp):
        image.load()
    # Not image.getexif(): the one for PNG decodes the pixels.
    getexif = Image.Image.getexif
    try:
        if getexif(image).get(_ORIENTATION, 1) == 1: return image
    except Exception:
        return image
    image.load()  # Pillow turns a TIFF here and drops its tag
    turn = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }.get(getexif(image).get(_ORIENTATION))
    if turn is None: return image
    image = image.transpose(turn)
    for key in ("exif", "Raw profile type exif", "XML:com.adobe.xmp", "xmp"):
        image.info.pop(key, None)  # or a processor would turn it again
    return image
