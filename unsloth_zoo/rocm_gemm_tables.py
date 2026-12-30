# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""RX 9070 / R9700 (gfx1201): hipBLASLt's size tables, changed. Kernels that now and then return wrong numbers are not
used, and products with 4,096 columns or rows get the fast kernels of their neighbours."""

import contextlib
import glob
import hashlib
import multiprocessing
import os
import re
import shutil
import tempfile
import zlib

__all__ = ["ARCHES", "ENV", "ENV_FAST", "LIBPATH", "STATE", "protect", "patched_table", "faster_table", "entries_left",
           "build_folder", "library_folder", "check_late", "settle", "for_children", "put_back", "without_our_tables"]

ENV = "UNSLOTH_ROCM_SAFE_BLAS"
ENV_FAST = "UNSLOTH_ROCM_FAST_BLAS"  # 0: the table's own kernels for 4,096 columns or rows
ARCHES, SAME_KERNELS = frozenset({"gfx1201"}), frozenset({"gfx1200"})
LIBPATH, USE_HIPBLASLT = "HIPBLASLT_TENSILE_LIBPATH", "ROCBLAS_USE_HIPBLASLT"
# Macro tile x unroll of the kernels with wrong results, and of those that were right in every test.
BAD = ("MT128x128x32_MI16x16x1", "MT32x32x128_MI16x16x1", "MT16x32x256_MI16x16x1")
GOOD = ("MT64x64x32_MI16x16x1", "MT64x64x64_MI16x16x1", "MT128x128x16_MI16x16x1")
_TRUE, _OFF = ("1", "on", "true", "yes"), ("0", "off", "false", "no")
_HIPBLASLT_WANTED = {"TORCH_BLAS_PREFER_HIPBLASLT": _TRUE, "TORCH_BLAS_PREFER_CUBLASLT": _TRUE,
                     "UNSLOTH_ROCM_PREFER_ROCBLAS": _OFF}
ROOM = 256 << 20  # a thread's first product needs 25 MiB for its library handle, or hipBLASLt ends the process
RIGHT_SINCE = (7, 14)  # HIP of the first ROCm without a wrong product in our tests (ROCm 10.2 has HIP 7.17)
# x @ W with exactly SLOW_LINE rows or columns gets kernels with tiny tiles, 3 to 16 times slower than those of the sizes
# beside it. Inner sizes below SLOW_FROM stay: there the tiny tiles are about as fast.
SLOW_LINE, SLOW_FROM, SLOW_TILE = 4096, 256, 32
# Only in the tables whose replaced entries were all timed on an R9700: sha256 of the unpacked files, by version of HIP.
FAST_TABLES = {
    (7, 13): frozenset((
        "86cf9fc2d2315700fc707375a3e534e091a79206696885613f6bba1925f69a19",
        "a3f7aedc85a4554945310ce44ad686905cb8b3d44b3a9a5321c06cabf9c3d98c",
        "32bed4de40cc5feeae2fa94e0ae58ef10fc5b2d061703b89f508685f466e75d2",
        "7939b404ce6f9ba6cb42719d842f98e31cbf26c322392b618d3e7a1ef4dc38ca",
    )),
    (7, 14): frozenset((
        "3eb856b187f2f46bddc32c71b1b373ff6b27286da7966de1499906845628531d",
        "2dbce6e983e25f4dd9aa4d63531202d9329c9638e5dd010872844569c12c6b5d",
        "2ec55b958c78b7e8043791fdf7b68bd4311a5baa53eb56f85256d82cec688e63",
        "2352e50b25537d80b84badd8d01c22ce9609bc96a26fdef505c64d555438a008",
    )),
    (7, 15): frozenset((  # ROCm 10.0
        "19d543049b17dfedaaa87652e4b9c88685cfea20d32b51f21d6faecf4e131ac1",
        "995ed19cf2f0e6fab65b9e9bf5a5edac1eefc76d29e63af4376edf1c61b727f4",
        "f925f4e83d66fe3c8a6cea103075fc2c311bb0508539ddef1ae9bf43d1378d73",
        "75d577c5bb70b5ea449f9933b66c683363c29a20496d2026e31c6b68042329d2",
    )),
    (7, 16): frozenset((  # ROCm 10.1
        "95370c72a1b6c9b94f87489b8c784a0d8769bd868b6a7c4c29d747afb84a88cb",
        "f9c56c5ff3849b8629111a37235d668158931456c74ac7fcb22c23574ed9deb8",
        "3a72ce283a832fb0fcd01a47cd94cf93d50202dc6ec383111da3bdbbbbac2ac8",
        "0eb3237f573a0c71af5ea1693929733c7ed8c5b91ae9cc4fc9d39c8edfd8a7f1",
    )),
    (7, 17): frozenset((  # ROCm 10.2
        "2b77b0bfd80a6caa88c2cfe8e6149be32fd3f4395944f7ab4d91debf79cbe8e3",
        "2b668912854867126a6e6aa0538fe430575653fb26f986f081772eadb4902765",
        "5ab9017ad96b890cf0e819974cfb98a03870e0ccfdd0398cbf5189f39e6552ea",
        "b64af890c7b9da9a2bf2ec6033e39e575c779c5870acaea718496b943f70f57f",
    )),
}
VERSION = 2  # of the rewriting below: part of the folder's name
# Fastest good kernels on an R9700, ROCm 7.13: (transposes, tile_settings, [(columns, rows, inner size)])
PREFERRED = (
    ("Ailk_Bljk", "MT128x128x16_LDSB0_ASEM16_CLR1_DTVA1_DTVB1_EPS0_GRVWA8_LBSPPA0_LBSPPB0_LPA0_LPB0_MIWT4_NLCA4_NLCB1_ONLL0_PGR1_PLR0_SIA3_SS0_SUM0_SVW8_TLDS1_ULSGRO0_VWA1_VWB4_WG32",
     ((1024, 512, 1024), (1024, 1475, 1024), (1024, 2048, 1024), (2048, 512, 2048), (3072, 512, 1024),
      (3072, 1475, 16), (3072, 1483, 3072), (3072, 2048, 1024), (4096, 512, 12288), (4096, 2048, 12288),
      (6144, 512, 2048),)),
    ("Ailk_Bljk", "MT128x128x16_LDSB0_ASEM1_CLR0_DTVA0_DTVB0_EPS1_GRVWA8_LBSPPA0_LBSPPB128_LPA0_LPB16_MIWT4_NLCA1_NLCB1_ONLL0_PGR1_PLR0_SIA3_SS1_SUM0_SVW4_TLDS1_ULSGRO0_VWA4_VWB4_WG32",
     ((3072, 1475, 1024), (3072, 1483, 1024),)),
    ("Ailk_Bljk", "MT128x128x16_LDSB1_ASEM1_CLR1_DTVA0_DTVB0_EPS0_GRVWA8_LBSPPA0_LBSPPB128_LPA0_LPB16_MIWT4_NLCA1_NLCB1_ONLL0_PGR2_PLR1_SIA2_SS1_SUM0_SVW4_TLDS1_ULSGRO1_VWA4_VWB4_WG32",
     ((2048, 512, 6144), (2048, 2048, 2048), (2048, 2048, 6144), (3072, 457, 128256), (3072, 512, 128256),
      (4096, 2048, 4096), (12288, 2048, 4096),)),
    ("Ailk_Bljk", "MT64x64x32_LDSB0_ASEM1_CLR1_DTVA0_DTVB0_EPS0_GRVWA8_LBSPPA1024_LBSPPB128_LPA16_LPB16_MIWT2_NLCA1_NLCB1_ONLL1_PGR2_PLR0_SIA1_SS0_SUM1_SVW8_TLDS1_ULSGRO0_VWA1_VWB1_WG32",
     ((12288, 512, 4096),)),
    ("Ailk_Bljk", "MT64x64x32_LDSB0_ASEM32_CLR1_DTVA0_DTVB1_EPS0_GRVWA8_LBSPPA1024_LBSPPB0_LPA16_LPB0_MIWT2_NLCA1_NLCB2_ONLL1_PGR2_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_ULSGRO0_VWA1_VWB1_WG32",
     ((1024, 2048, 3072), (2048, 1475, 1024), (4096, 512, 4096), (6144, 2048, 2048),)),
    ("Ailk_Bljk", "MT64x64x64_LDSB0_ASEM1_CLR1_DTVA1_DTVB0_EPS0_GRVWA8_LBSPPA0_LBSPPB256_LPA0_LPB16_MIWT2_NLCA2_NLCB1_ONLL0_PGR2_PLR1_SIA3_SS0_SUM0_SVW8_TLDS1_ULSGRO0_VWA1_VWB2_WG32",
     ((1024, 512, 3072), (1024, 512, 151936),)),
    ("Ailk_Bljk", "MT64x64x64_LDSB0_ASEM1_CLR1_DTVA1_DTVB0_EPS0_GRVWA8_LBSPPA0_LBSPPB256_LPA0_LPB16_MIWT2_NLCA2_NLCB1_ONLL0_PGR2_PLR1_SIA3_SS1_SUM0_SVW1_TLDS1_ULSGRO0_VWA1_VWB2_WG32",
     ((1024, 449, 151936),)),
    ("Ailk_Bljk", "MT64x64x64_LDSB0_ASEM1_CLR1_DTVA1_DTVB0_EPS1_GRVWA8_LBSPPA0_LBSPPB256_LPA0_LPB16_MIWT2_NLCA2_NLCB1_ONLL0_PGR1_PLR1_SIA3_SS0_SUM0_SVW8_TLDS1_ULSGRO0_VWA1_VWB2_WG32",
     ((3072, 1483, 8192),)),
    ("Alik_Bljk", "MT64x64x32_LDSB0_CLR0_DTVB0_EPS0_GRVWA8_GRVWB8_LBSPPA128_LBSPPB128_LPB16_NLCB1_ONLL1_PGR1_PLR0_SIA1_SS0_SUM1_SVW8_TLDS2_VWA1_VWB1",
     ((1024, 512, 3072),)),
    ("Alik_Bljk", "MT64x64x32_LDSB0_CLR0_DTVB1_EPS1_GRVWA8_GRVWB8_LBSPPA128_LBSPPB0_LPB0_NLCB2_ONLL1_PGR1_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_VWA1_VWB1",
     ((2048, 512, 2048), (4096, 512, 4096),)),
    ("Alik_Bljk", "MT64x64x32_LDSB0_CLR1_DTVB1_EPS0_GRVWA8_GRVWB8_LBSPPA128_LBSPPB0_LPB0_NLCB2_ONLL1_PGR2_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_VWA1_VWB1",
     ((6144, 512, 2048),)),
    ("Alik_Bljk", "MT64x64x64_LDSB0_CLR1_DTVB1_EPS0_GRVWA8_GRVWB8_LBSPPA256_LBSPPB0_LPB0_NLCB4_ONLL0_PGR2_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_VWA2_VWB2",
     ((1024, 1475, 1024), (2048, 2048, 6144), (4096, 512, 12288),)),
    ("Alik_Bljk", "MT64x64x64_LDSB0_CLR1_DTVB1_EPS1_GRVWA8_GRVWB8_LBSPPA256_LBSPPB0_LPB0_NLCB4_ONLL0_PGR1_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_VWA2_VWB2",
     ((2048, 512, 6144),)),
    ("Alik_Bljk", "MT64x64x64_LDSB0_CLR1_DTVB1_EPS1_GRVWA8_GRVWB8_LBSPPA256_LBSPPB0_LPB0_NLCB4_ONLL0_PGR1_PLR1_SIA3_SS1_SUM0_SVW2_TLDS1_VWA2_VWB2",
     ((1024, 512, 1024), (1024, 1475, 2048), (1024, 1475, 3072), (2048, 1475, 1024), (3072, 1483, 8192),
      (128256, 512, 3072),)),
    ("Alik_Bljk", "MT64x64x64_LDSB0_CLR1_DTVB1_EPS1_GRVWA8_GRVWB8_LBSPPA256_LBSPPB0_LPB0_NLCB4_ONLL0_PGR1_PLR1_SIA3_SS1_SUM1_SVW2_TLDS1_VWA2_VWB2",
     ((1024, 1475, 16), (1024, 1483, 3072), (1024, 2048, 1024), (1024, 2048, 3072), (2048, 2048, 2048),
      (3072, 512, 1024), (3072, 1475, 1024), (3072, 1483, 3072), (3072, 2048, 1024), (4096, 2048, 4096),
      (4096, 2048, 12288), (6144, 2048, 2048), (8192, 1483, 3072), (12288, 512, 4096), (12288, 2048, 4096),
      (151936, 449, 1024), (151936, 512, 1024),)),
    # Fallbacks for ROCm 7.0 to 7.11, which lack some of the kernels above.
    ("Ailk_Bljk", "MT64x64x32_LDSB0_ASEM32_CLR0_DTVA0_DTVB1_EPS0_GRVWA8_LBSPPA1024_LBSPPB0_LPA16_LPB0_MIWT2_NLCA1_NLCB2_ONLL1_PGR2_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_ULSGRO0_VWA1_VWB1_WG32",
     ((2048, 512, 2048),)),
    ("Ailk_Bljk", "MT64x64x32_LDSB0_ASEM32_CLR1_DTVA0_DTVB1_EPS0_GRVWA8_LBSPPA1024_LBSPPB0_LPA16_LPB0_MIWT2_NLCA1_NLCB2_ONLL1_PGR1_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_ULSGRO0_VWA1_VWB1_WG32",
     ((3072, 1475, 16),)),
    ("Ailk_Bljk", "MT64x64x32_LDSB0_ASEM32_CLR1_DTVA0_DTVB1_EPS0_GRVWA8_LBSPPA1024_LBSPPB0_LPA16_LPB0_MIWT2_NLCA1_NLCB2_ONLL1_PGR2_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_ULSGRO0_VWA1_VWB1_WG32",
     ((1024, 449, 151936), (1024, 512, 1024), (1024, 512, 3072), (1024, 512, 151936), (1024, 1475, 1024),
      (1024, 2048, 3072), (2048, 1475, 1024), (2048, 2048, 2048), (2048, 2048, 6144), (3072, 512, 128256),
      (3072, 1475, 1024), (3072, 1483, 8192), (3072, 2048, 1024), (4096, 512, 4096), (4096, 512, 12288),
      (4096, 2048, 12288), (6144, 2048, 2048), (12288, 2048, 4096),)),
    ("Ailk_Bljk", "MT64x64x32_LDSB0_ASEM32_CLR1_DTVA0_DTVB1_EPS1_GRVWA8_LBSPPA1024_LBSPPB0_LPA16_LPB0_MIWT2_NLCA1_NLCB2_ONLL1_PGR1_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_ULSGRO0_VWA1_VWB1_WG32",
     ((3072, 457, 128256),)),
    ("Ailk_Bljk", "MT64x64x32_LDSB1_ASEM32_CLR0_DTVA0_DTVB1_EPS0_GRVWA8_LBSPPA1024_LBSPPB0_LPA16_LPB0_MIWT2_NLCA1_NLCB2_ONLL1_PGR2_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_ULSGRO0_VWA1_VWB1_WG32",
     ((1024, 2048, 1024), (3072, 1483, 3072), (4096, 2048, 4096), (12288, 512, 4096),)),
    ("Ailk_Bljk", "MT64x64x32_LDSB1_ASEM32_CLR1_DTVA0_DTVB1_EPS0_GRVWA8_LBSPPA1024_LBSPPB0_LPA16_LPB0_MIWT2_NLCA1_NLCB2_ONLL1_PGR2_PLR1_SIA3_SS1_SUM1_SVW1_TLDS1_ULSGRO0_VWA1_VWB1_WG32",
     ((2048, 512, 6144), (3072, 512, 1024), (3072, 1483, 1024), (6144, 512, 2048),)),
    ("Alik_Bljk", "MT64x64x32_LDSB0_CLR0_DTVB0_EPS0_GRVWA8_GRVWB8_LBSPPA128_LBSPPB128_LPB16_NLCB1_ONLL1_PGR1_PLR0_SIA1_SS0_SUM1_SVW8_TLDS2_VWA1_VWB1",
     ((1024, 512, 3072), (1024, 1475, 16), (3072, 1483, 8192), (4096, 2048, 12288),)),
    ("Alik_Bljk", "MT64x64x32_LDSB0_CLR0_DTVB1_EPS0_GRVWA1_GRVWB8_LBSPPA128_LBSPPB0_LPB0_NLCB2_ONLL1_PGR2_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_VWA1_VWB1",
     ((2048, 2048, 6144),)),
    ("Alik_Bljk", "MT64x64x32_LDSB0_CLR0_DTVB1_EPS0_GRVWA8_GRVWB8_LBSPPA128_LBSPPB0_LPB0_NLCB2_ONLL1_PGR2_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_VWA1_VWB1",
     ((1024, 1475, 1024), (4096, 512, 12288),)),
    ("Alik_Bljk", "MT64x64x32_LDSB0_CLR0_DTVB1_EPS1_GRVWA8_GRVWB8_LBSPPA128_LBSPPB0_LPB0_NLCB2_ONLL1_PGR1_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_VWA1_VWB1",
     ((1024, 1475, 3072), (1024, 1483, 3072), (1024, 2048, 3072), (2048, 512, 2048), (2048, 512, 6144),
      (3072, 1483, 3072), (4096, 512, 4096),)),
    ("Alik_Bljk", "MT64x64x32_LDSB0_CLR1_DTVB1_EPS0_GRVWA4_GRVWB8_LBSPPA128_LBSPPB0_LPB0_NLCB2_ONLL1_PGR2_PLR1_SIA3_SS0_SUM1_SVW8_TLDS1_VWA1_VWB1",
     ((1024, 1475, 2048), (4096, 2048, 4096), (12288, 512, 4096), (12288, 2048, 4096), (128256, 512, 3072),)),
    ("Alik_Bljk", "MT64x64x32_LDSB0_CLR1_DTVB1_EPS0_GRVWA8_GRVWB8_LBSPPA128_LBSPPB0_LPB0_NLCB2_ONLL1_PGR2_PLR1_SIA3_SS0_SUM1_SVW8_TLDS2_VWA1_VWB1",
     ((1024, 512, 1024), (1024, 2048, 1024), (2048, 1475, 1024), (3072, 512, 1024), (3072, 1475, 1024),
      (3072, 2048, 1024), (6144, 512, 2048), (6144, 2048, 2048), (8192, 1483, 3072), (151936, 512, 1024),)),
    ("Alik_Bljk", "MT64x64x32_LDSB1_CLR0_DTVB1_EPS0_GRVWA8_GRVWB8_LBSPPA128_LBSPPB0_LPB0_NLCB2_ONLL1_PGR2_PLR1_SIA3_SS0_SUM1_SVW8_TLDS2_VWA1_VWB1",
     ((2048, 2048, 2048), (151936, 449, 1024),)),
)
NEIGHBOURS = 1  # for all other sizes: the kernel most used by that many nearest entries with a good one
STATE = {}

_INT = rb"(?:[\x00-\x7f]|\xcc.|\xcd..|\xce....|\xcf.{8})"
_ENTRY = re.compile(rb"[\x82-\x84]\xa3key[\x90-\x9f]((?:" + _INT + rb"){2,6}?)\xa5index(\xcd..|\xce....)", re.S)
_NAME = re.compile(rb"\xa4name(?:[\xa0-\xbf]|\xd9.|\xda..)(Cijk_[A-Za-z0-9_\-]+)", re.S)
_NUMBER = re.compile(rb"\xa5index(\xcd..|\xce....)\xa6ideals", re.S)
_EXACT, _NEAREST = b"EqualityMatching", b"GridBasedMatching"
_SIZES = {0xcc: 1, 0xcd: 2, 0xce: 4, 0xcf: 8}


def _ints(data):
    """The unsigned msgpack integers in data."""
    out, i = [], 0
    while i < len(data):
        size = _SIZES.get(data[i], 0)
        out.append(int.from_bytes(data[i + 1:i + 1 + size], "big") if size else data[i])
        i += 1 + size
    return out


def _zeros(data):
    """The same integers with the value 0, each as long as before."""
    out, i = bytearray(len(data)), 0
    while i < len(data):
        size = _SIZES.get(data[i], 0)
        out[i] = data[i] if size else 0
        i += 1 + size
    return bytes(out)


def _names_bad(data):
    return any(family.encode() in data for family in BAD)


def _is(name, families):
    return any(family in name for family in families)


def _read_table(data):
    """({number: kernel name}, [(sizes, number, start and end of the number, start of the sizes)])"""
    names, numbers = list(_NAME.finditer(data)), list(_NUMBER.finditer(data))
    kernels, k = {}, 0
    for number in numbers:  # a kernel's name comes before its number; ROCm 10.2 has a second one for its source
        own = []
        while k < len(names) and names[k].start() < number.start():
            own.append(names[k][1].decode())
            k += 1
        if not own or len({(_is(name, BAD), _is(name, GOOD)) for name in own}) != 1:
            raise ValueError("the kernel list has another layout")
        kernels[_ints(number[1])[0]] = own[0]
    if not kernels or k != len(names) or len(kernels) != len(numbers):
        raise ValueError("the kernel list has another layout")
    entries = [(_ints(m[1]), _ints(m[2])[0], m.start(2), m.end(2), m.start(1)) for m in _ENTRY.finditer(data)]
    if len(entries) != data.count(b"\xa3key") or any(e[1] not in kernels for e in entries) \
            or len({len(e[0]) for e in entries}) != 1:
        raise ValueError("the size table has another layout")
    return kernels, entries


def entries_left(data):
    if not _names_bad(data):
        return []
    kernels, entries = _read_table(data)
    return [e[0] for e in entries if any(e[0]) and _is(kernels[e[1]], BAD)]


def _preferred(kernels, uses):
    """A kernel matches with the same tile and at most 3 differing settings; per size the first PREFERRED match wins."""
    out, settings = {}, {number: set(kernels[number].split("_")) for number in uses}
    for transposes, wanted, sizes in PREFERRED:
        tile, *wanted = wanted.split("_")
        same = [(len(settings[n].intersection(wanted)), uses[n], -n) for n in uses
                if f"Cijk_{transposes}_" in kernels[n] and f"_{tile}_" in kernels[n]]
        if same and max(same)[0] >= len(wanted) - 3:
            for size in sizes:
                out.setdefault(size, -max(same)[2])
    return list(out.items())


def _most_used(numbers):
    return max(numbers, key = lambda n: (numbers.count(n), -numbers.index(n)))


def patched_table(data):
    import numpy as np

    if not _names_bad(data):
        return data
    kernels, entries = _read_table(data)
    bad = [e for e in entries if _is(kernels[e[1]], BAD)]
    good = [e for e in entries if _is(kernels[e[1]], GOOD)]
    if not bad:
        return data
    new = bytearray(data)
    if not good:
        # A list of exact sizes, asked before the general table: a size of 0 never comes, so that one answers.
        if data.count(_EXACT) != 1 or _NEAREST in data:
            raise ValueError("no replacement in the size table")
        for e in bad:
            new[e[4]:e[2] - 6] = _zeros(data[e[4]:e[2] - 6])
        return bytes(new)
    def log(sizes):
        return np.log(np.maximum(np.array(sizes, dtype = np.float32), 1))

    uses = {}
    for e in good:
        uses[e[1]] = uses.get(e[1], 0) + 1
    points = _preferred(kernels, uses)
    for size in {e[3] - e[2] for e in bad}:  # a number of 3 bytes (below 65536) or 5: the file must keep its length
        rows = [e for e in bad if e[3] - e[2] == size]
        fits = [e for e in good if e[1] < 1 << 8 * (size - 1)]
        if not fits:
            raise ValueError("no replacement in the size table")
        places = log([e[0] for e in fits])
        timed = [p for p in points if p[1] < 1 << 8 * (size - 1)] if len(rows[0][0]) == 4 else []
        for start in range(0, len(rows), 256):
            part = rows[start:start + 256]
            far = ((log([e[0] for e in part])[:, None] - places[None]) ** 2).sum(-1)
            chosen = [_most_used([fits[k][1] for k in row]) for row in np.argsort(far, axis = 1, kind = "stable")[:, :NEIGHBOURS].tolist()]
            if timed:
                # Sizes in a table: columns, rows, batch, inner size.
                far_timed = ((log([(e[0][0], e[0][1], e[0][3]) for e in part])[:, None] - log([p[0] for p in timed])[None]) ** 2).sum(-1)
                for i, (k, near) in enumerate(zip(far_timed.argmin(1).tolist(), far_timed.min(1).tolist())):
                    if near <= max(1.0, float(far[i].min())):
                        chosen[i] = timed[k][1]
            for e, number in zip(part, chosen):
                new[e[2] + 1:e[3]] = number.to_bytes(size - 1, "big")
    return bytes(new)


def _tile(name):
    found = re.search(r"_MT(\d+)x(\d+)x", name)
    return (int(found[1]), int(found[2])) if found else (0, 0)


def _is_slow(sizes, name):
    return len(sizes) == 4 and SLOW_LINE in sizes[:2] and min(sizes[0], sizes[1], sizes[3]) >= SLOW_FROM and "_Ailk_Bljk_" in name \
        and 0 < min(_tile(name)) <= SLOW_TILE


def _is_faster(name, than, right):
    (a, b), (c, d) = _tile(name), _tile(than)
    return a * b > c * d and min(a, b) > SLOW_TILE and _is(name, right)


def faster_table(data, right):
    import numpy as np

    kernels, entries = _read_table(data)
    slow = [e for e in entries if _is_slow(e[0], kernels[e[1]])]
    beside = [e for e in entries if len(e[0]) == 4 and SLOW_LINE not in e[0][:2]]
    if not slow or not beside:
        return data

    def log(sizes):
        return np.log(np.maximum(np.array(sizes, dtype = np.float64), 1))

    new, places = bytearray(data), log([(c, r, k) for (c, r, _, k), *_ in beside])
    for (columns, rows, _, inner), number, start, end, _ in slow:
        # The line's last inner size serves all larger ones too.
        far = ((places - log([(columns, rows, 2 * inner if inner == SLOW_LINE else inner)])) ** 2).sum(1)
        for i in np.argsort(far, kind = "stable")[:20]:
            other = beside[i][1]
            if other < 1 << 8 * (end - start - 1):  # the file must keep its length
                if _is_faster(kernels[other], kernels[number], right):
                    new[start + 1:end] = other.to_bytes(end - start - 1, "big")
                break
    return bytes(new)


def library_folder(torch_module):
    roots = []
    try:
        with open("/proc/self/maps", encoding = "utf-8", errors = "replace") as f:
            roots += [os.path.dirname(line.split(None, 5)[5].strip()) for line in f if "libhipblaslt.so" in line]
    except OSError:
        pass
    torch_lib = os.path.join(os.path.dirname(os.path.abspath(torch_module.__file__)), "lib")
    site = os.path.dirname(os.path.dirname(torch_lib))
    roots.append(torch_lib)
    for part in ("lib", "bin"):
        roots += sorted(glob.glob(os.path.join(site, "_rocm_sdk_libraries*", part)))
    for root in roots:
        folder = os.path.join(os.path.realpath(root), "hipblaslt", "library")
        if os.path.isdir(folder):
            return folder
    return None


def _cache_root():
    # "~" stays as it is without HOME and a passwd entry (containers): a relative path would break at the next chdir.
    return os.path.abspath(os.path.join(os.path.expanduser("~"), ".cache", "unsloth", "hipblaslt"))


def _wanted(name, archs):
    """The tables of bf16 / fp16 products for these chips."""
    return name.startswith("TensileLibrary_") and name.endswith(tuple(f"_{a}.dat{z}" for a in archs for z in ("", ".zlib"))) \
        and re.search(r"_(BB|HH)_", name) is not None


def _read(path):
    with open(path, "rb") as f:
        data = f.read()
    return zlib.decompress(data) if path.endswith(".zlib") else data


def _files(folder):
    """ROCm 10 has a subfolder per chip, but reads one flat folder where LIBPATH is set."""
    found = {}
    for at, _, names in os.walk(folder):
        for name in names:
            if name in found:
                raise ValueError(f"two files are called {name}")
            found[name] = os.path.join(at, name)
    return dict(sorted(found.items()))


def _link(source, target):
    try:
        os.symlink(source, target)
    except OSError:  # Windows without the right to make symbolic links; copies would take over 1 GB
        os.link(source, target)


def _whole(folder, files, archs):
    """False after a cache cleaner, a crash while writing, or a run with sudo whose folder this user cannot read."""
    try:
        for f, path in files.items():
            target = os.path.join(folder, f)
            if not _wanted(f, archs):
                os.stat(target)
            elif len(_read(target)) != os.path.getsize(path) and not f.endswith(".zlib"):
                return False
    except (OSError, zlib.error):
        return False
    return True


def _proven(old, new, wrong = True, slow = False):
    """Checks the new bytes, so that tables of an unknown ROCm version are safe or not used at all."""
    kernels, entries = _read_table(old)
    try:
        kernels_now, entries_now = _read_table(new)
    except ValueError:
        return False
    if len(new) != len(old) or kernels_now != kernels or len(entries_now) != len(entries):
        return False
    named = {number for _, number, *_ in entries}  # kernels this size table already uses
    at = 0
    for (sizes, number, start, end, first), (sizes_now, now, *place) in zip(entries, entries_now):
        if place != [start, end, first]:
            return False
        was_bad, was_slow = wrong and _is(kernels[number], BAD), slow and _is_slow(sizes, kernels[number])
        if was_bad:
            if any(sizes_now) and (sizes_now != sizes or now not in named or not _is(kernels[now], GOOD)):
                return False
        elif was_slow and now != number:
            if sizes_now != sizes or now not in named or not _is_faster(kernels[now], kernels[number], _right(wrong)):
                return False
        if was_bad or was_slow:
            if old[at:first] != new[at:first] or old[end:end + 1] != new[end:end + 1]:
                return False
            at = end
    return old[at:] == new[at:] and not (wrong and entries_left(new))


def _right(wrong):
    return GOOD if wrong else GOOD + BAD


def build_folder(source, archs, root = None, wrong = True, fast = ()):
    """None if nothing is to be changed; ValueError for tables we do not understand. fast: sha256 of the tables to speed up."""
    root, archs, fast = root or _cache_root(), sorted(archs), sorted(fast)
    files = _files(source)
    tag = hashlib.sha256(repr((VERSION, os.path.realpath(source), BAD, GOOD, PREFERRED, NEIGHBOURS, wrong, fast)).encode())
    for f, path in files.items():
        if _wanted(f, archs):
            with open(path, "rb") as h:
                tag.update(f.encode() + b"\0" + hashlib.sha256(h.read()).digest())
        else:
            info = os.stat(path)
            tag.update(repr((f, info.st_size, info.st_mtime_ns)).encode())
    name = os.path.join(root, f"{'_'.join(archs)}_{tag.hexdigest()[:16]}")
    for folder in (name, name + "_2", name + "_3"):  # a damaged one stays: another process may be replacing it too
        if not os.path.isdir(folder):
            break
        if _whole(folder, files, archs):
            return folder
    else:
        raise ValueError("the changed tables in the cache are damaged")
    if os.path.isfile(name + ".clean"):
        return None
    tables = {f: _read(path) for f, path in files.items() if _wanted(f, archs)}
    if not tables or not all(b"Cijk_" in data for data in tables.values()):
        raise ValueError("no matmul tables that we can read")
    new, bad = {}, wrong and any(map(_names_bad, tables.values()))
    known = {f for f, data in tables.items() if fast and hashlib.sha256(data).hexdigest() in fast}
    for f, data in tables.items():
        patched = patched_table(data) if bad else data
        if f in known:
            patched = faster_table(patched, _right(wrong))
        if patched != data:
            new[f] = patched
    if not new:
        with contextlib.suppress(OSError):  # only saves reading them again
            os.makedirs(root, mode = 0o700, exist_ok = True)
            open(name + ".clean", "w").close()
        return None
    os.makedirs(root, mode = 0o700, exist_ok = True)
    work = tempfile.mkdtemp(prefix = "build_", dir = root)
    try:
        for f, path in files.items():
            target = os.path.join(work, f)
            if f not in new:
                _link(os.path.abspath(path), target)
                continue
            with open(target, "wb") as h:
                h.write(zlib.compress(new[f]) if f.endswith(".zlib") else new[f])
            if not _proven(tables[f], _read(target), wrong, f in known):
                raise ValueError(f"the changed copy of {f} did not pass its check")
        try:
            os.rename(work, folder)
        except OSError:
            if not os.path.isdir(folder):  # else another process was faster
                raise
    finally:
        shutil.rmtree(work, ignore_errors = True)
    return folder


def _say(text):
    """Must not stop an import: a path in text may not fit the encoding of a redirected output."""
    with contextlib.suppress(Exception):
        try:
            print(text)
        except UnicodeEncodeError:
            print(text.encode("ascii", "backslashreplace").decode())


def _version(torch_module):
    version = getattr(torch_module, "version", None)
    found = re.match(r"(\d+)\.(\d+)", str(getattr(version, "hip", None) or ""))
    name = str(getattr(version, "rocm", None) or "")
    if not name and "+rocm" in str(getattr(torch_module, "__version__", "")):
        name = str(torch_module.__version__).split("+rocm", 1)[1]
    return tuple(map(int, found.groups())) if found else (0, 0), f"ROCm {name}".strip()


def _ours(path, root = None):
    try:
        return os.path.dirname(os.path.realpath(path)) == os.path.realpath(root or _cache_root())
    except OSError:
        return False


def without_our_tables(environ, root = None):
    """For programs that may bring their own hipBLASLt: our tables belong to the version of this torch only."""
    environ = dict(environ)
    if environ.get(LIBPATH) and _ours(environ[LIBPATH], root):
        del environ[LIBPATH]
    return environ


def put_back(environ = None):
    """Set our setting again after settle has taken it out, until the next settle."""
    environ = os.environ if environ is None else environ
    ours = STATE.get("setting")
    if ours is None or ours[0] in environ:
        return False
    environ[ours[0]] = ours[1]
    return True


@contextlib.contextmanager
def for_children(environ = None):
    """Our setting while workers start that use this torch but do not import unsloth (vLLM's engine)."""
    environ = os.environ if environ is None else environ
    out = put_back(environ)
    try:
        yield
    finally:
        if out:
            environ.pop(STATE["setting"][0], None)


def _products_may_have_run(torch_module):
    try:
        cuda = torch_module.cuda
        return bool(cuda.is_initialized()) and any(cuda.max_memory_allocated(i) for i in range(cuda.device_count()))
    except Exception:
        return False


def _need_room(torch_module, device = None):
    if torch_module.cuda.mem_get_info(device)[0] < ROOM:
        raise MemoryError("the card is full")


def _runs_bad_kernel(torch_module):
    """Runs one product whose size had a bad kernel in every version we know; None if no name is found."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        _need_room(torch_module)  # last: another thread can fill the card while the profiler starts
        a, b = (torch_module.ones(*size, device = "cuda", dtype = torch_module.bfloat16) for size in ((1024, 64), (64, 1024)))
        a @ b
        torch_module.cuda.synchronize()
    names = [e.name for e in p.events() if "Cijk_" in e.name]
    return any(_is(name, BAD) for name in names) if names else None


def protect(torch_module, archs, environ = None, root = None, say = _say):
    """Runs at import and must not start the card; archs are the chips of the visible cards."""
    environ = os.environ if environ is None else environ
    asked = environ.get(ENV, "").strip().lower() in ("all", "rocblas")
    archs = (ARCHES | SAME_KERNELS if asked else ARCHES).intersection(archs)
    if not archs:
        return None
    STATE["how"] = _protect(torch_module, archs, environ, root, say)
    STATE["setting"] = _ours_in(environ)
    return STATE["how"]


def _ours_in(environ):
    name = {"tables": LIBPATH, "faster": LIBPATH, "rocblas": USE_HIPBLASLT}.get(STATE.get("how"))
    return (name, environ[name]) if name is not None and name in environ else None


def check_late(torch_module, environ = None, say = _say):
    """Call once PyTorch prefers rocBLAS: both libraries read their setting once, at the process's first product."""
    environ = os.environ if environ is None else environ
    ours = _ours_in(environ)
    if ours is None or not _products_may_have_run(torch_module):
        return
    if STATE["how"] == "faster":
        STATE["how"] = "too late"
        del environ[ours[0]]
        return
    advice = f"Import unsloth first, or start Python with {ours[0]}={ours[1]}"
    try:
        bad = _runs_bad_kernel(torch_module)
    except MemoryError:  # The setting stays: perhaps no product has read it yet.
        say(f"Unsloth: this Radeon's memory is too full to check whether matmuls that ran before `import unsloth` have loaded "
            f"ROCm kernels that can return wrong numbers. {advice}")
        return
    except Exception:
        return
    del environ[ours[0]]
    if bad:
        STATE["how"] = "too late"
        say(f"Unsloth: some of ROCm's matmul kernels can return wrong numbers on this Radeon, and matmuls that ran before "
            f"`import unsloth` have loaded them. {advice}")


def settle(torch_module, model, environ = None):
    """A small GPU matmul makes ROCm read our setting, then we unset it: child programs may bring another ROCm."""
    environ = os.environ if environ is None else environ
    ours = _ours_in(environ)
    if ours is None:
        return False
    try:
        device = next(p.device for p in model.parameters() if p.device.type == "cuda")
        _need_room(torch_module, device)
        x = torch_module.ones(8, 8, device = device, dtype = torch_module.bfloat16)
        (x @ x).sum().item()
    except Exception:  # The setting stays, and the first product that works reads it.
        return False
    del environ[ours[0]]
    return True


def _protect(torch_module, archs, environ, root, say):
    choice = environ.get(ENV, "1").strip().lower()
    if choice in _OFF:
        return "off"
    if environ.get(USE_HIPBLASLT) or (environ.get(LIBPATH) and not _ours(environ[LIBPATH], root)):
        return "user"
    environ.pop(LIBPATH, None)  # from a parent process, whose hipBLASLt may be another version
    version, rocm = _version(torch_module)
    fast = () if environ.get(ENV_FAST, "1").strip().lower() in _OFF else FAST_TABLES.get(version, ())
    if choice != "rocblas" and version >= RIGHT_SINCE:
        try:
            source = library_folder(torch_module) if fast else None
            folder = source and build_folder(source, archs, root, wrong = False, fast = fast)
        except Exception as error:
            STATE["error"], folder = f"{type(error).__name__}: {error}", None
        if folder:
            environ[LIBPATH] = folder
        return "faster" if folder else "not needed"
    reason = f"{ENV}=rocblas"
    if choice != "rocblas":
        try:
            source = library_folder(torch_module)
            if source is None:
                raise ValueError("hipBLASLt's kernel files were not found")
            try:
                folder = build_folder(source, archs, root, fast = fast)
            except Exception:
                if not fast:
                    raise
                folder = build_folder(source, archs, root)
            if folder is None:
                return "not needed"
            environ[LIBPATH] = folder
            if environ.get("LOCAL_RANK", "0") == "0" and multiprocessing.parent_process() is None:
                say(f"Unsloth: some matmul kernels of {rocm} can return wrong numbers on this Radeon. Unsloth uses others, "
                    f"which can make training steps a few percent slower. PyTorch with ROCm 7.14 or newer does not need "
                    f"this. {ENV}=0 turns it off.")
            return "tables"
        except Exception as error:
            STATE["error"] = reason = f"{type(error).__name__}: {error}"
    if any(environ.get(k, "").strip().lower() in values for k, values in _HIPBLASLT_WANTED.items()):
        # Then PyTorch asks hipBLASLt itself and rocBLAS has no say.
        say(f"Unsloth: some of ROCm's matmul kernels can return wrong numbers on this Radeon and could not be replaced "
            f"({reason}). Unset {' and '.join(k for k in _HIPBLASLT_WANTED if k in environ)} to use slower, safe ones.")
        return "unprotected"
    environ[USE_HIPBLASLT] = "0"
    say(f"Unsloth: matmuls on this Radeon use slower kernels, as ROCm's fast ones can return wrong numbers here and could "
        f"not be replaced ({reason}). {ENV}=0 turns this off.")
    return "rocblas"
