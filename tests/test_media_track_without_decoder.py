# SPDX-License-Identifier: AGPL-3.0-only
"""PyAV before 19 ends the process when a track without a decoder is decoded, so each read runs in its own process."""

import subprocess
import sys
from pathlib import Path

import pytest

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")
pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


def _movie(path, picture, sound):
    with av.open(str(path), "w", format = "mov") as out:
        video = out.add_stream("mpeg4", rate = 10)
        video.width = video.height = 32
        video.pix_fmt = "yuv420p"
        audio = out.add_stream("aac", rate = 16000)
        audio.layout = "mono"
        for i in range(30):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 8, np.uint8), format = "rgb24")
            out.mux(video.encode(frame))
        for i in range(47):
            tone = av.AudioFrame.from_ndarray(np.zeros((1, 1024), np.float32), format = "fltp", layout = "mono")
            tone.sample_rate, tone.pts = 16000, i * 1024
            out.mux(audio.encode(tone))
        out.mux(video.encode())
        out.mux(audio.encode())
    # An unknown codec tag without the esds box that names the codec.
    tracks = path.read_bytes().split(b"stsd")
    for i, (known, old, new) in enumerate(((picture, b"mp4v", b"zpv1"), (sound, b"mp4a", b"ac-4")), 1):
        if not known:
            tracks[i] = tracks[i].replace(old, new, 1).replace(b"esds", b"free", 1)
    path.write_bytes(b"stsd".join(tracks))
    with av.open(str(path)) as movie:
        assert [s.codec_context is not None for s in movie.streams] == [picture, sound]
    return str(path)


def _run(code, path):
    done = subprocess.run(
        [sys.executable, "-c", code, path], capture_output = True, text = True, cwd = ROOT
    )
    return done.returncode, done.stdout[-200:] + done.stderr[-600:]


READ = (
    "import sys; from unsloth_zoo import vision_utils as v; "
    "print('FRAMES', len(v._read_video_torchvision({'video': sys.argv[1], 'nframes': 4})[0]))"
)


@pytest.mark.parametrize("threads", ["0", "1"])  # 0 is the plain decode of a datasets.map worker
def test_a_picture_without_a_decoder_raises(tmp_path, monkeypatch, threads):
    monkeypatch.setenv("UNSLOTH_VIDEO_DECODE_THREADS", threads)
    status, text = _run(READ, _movie(tmp_path / "apv.mov", False, True))
    assert status == 1 and "H.264" in text, (status, text)


@pytest.mark.parametrize("threads", ["0", "1"])  # 0 is the plain decode of a datasets.map worker
def test_sound_without_a_decoder_does_not_stop_the_picture(tmp_path, monkeypatch, threads):
    monkeypatch.setenv("UNSLOTH_VIDEO_DECODE_THREADS", threads)
    status, text = _run(READ, _movie(tmp_path / "ac4.mov", True, False))
    assert status == 0 and "FRAMES 4" in text, (status, text)


def test_a_file_object_is_left_at_its_position(tmp_path):
    from unsloth_zoo import vision_utils

    with open(_movie(tmp_path / "ok.mov", True, True), "rb") as movie:
        assert not vision_utils._has_track_without_decoder(movie)
        assert movie.tell() == 0


def test_decision_sound_without_a_decoder_is_refused(tmp_path):
    pytest.importorskip("mlx.core", exc_type = ImportError)
    code = (
        "import sys, base64; from unsloth_zoo.mlx import decision as d; "
        "d._decode_audio(['data:audio/mp4;base64,' + base64.b64encode(open(sys.argv[1], 'rb').read()).decode()])"
    )
    status, text = _run(code, _movie(tmp_path / "ac4.mov", True, False))
    assert status == 1 and "could not be decoded" in text, (status, text)
