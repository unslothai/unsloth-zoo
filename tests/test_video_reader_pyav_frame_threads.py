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

"""PyAV video reads use this process's share of the CPUs; frames and errors stay those of the plain decode."""

import multiprocessing
import random
import sys

import pytest

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from unsloth_zoo import dataset_num_proc, vision_utils  # noqa: E402

SWITCH = "UNSLOTH_VIDEO_DECODE_THREADS"


@pytest.fixture(scope = "module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    base = np.random.default_rng(0).integers(0, 256, (24, 40, 3), dtype = np.uint8)
    with av.open(str(path), "w", options = {"movflags": "faststart"}) as container:
        stream = container.add_stream("libx264", rate = 24)
        stream.width, stream.height, stream.pix_fmt = 320, 192, "yuv420p"
        stream.options = {"bf": "3", "g": "30", "threads": "1"}
        for i in range(72):
            image = np.ascontiguousarray(np.kron(np.roll(base, i, axis = 1), np.ones((8, 8, 1), np.uint8)))
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format = "rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.fixture
def cpus(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    for name in ("LOCAL_WORLD_SIZE", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(dataset_num_proc, "_usable_cpus", lambda: 32)
    return monkeypatch


def _outcome(path, *args):
    try:
        video, info = vision_utils._read_video_pyav(str(path), *args)
    except Exception as exc:
        return type(exc).__name__, str(exc)
    return video.numpy().tobytes(), tuple(video.shape), info


@pytest.fixture
def codecs(cpus):
    """The video codec of every clip opened: its thread settings outlive the container."""
    found, real = [], av.open

    def record(*args, **kwargs):
        container = real(*args, **kwargs)
        found.append(container.streams.video[0].codec_context)
        return container

    cpus.setattr(av, "open", record)
    return found


def test_pyav_read_uses_frame_threads(clip, codecs):
    vision_utils._read_video_pyav(str(clip))
    codec, = codecs
    assert "FRAME" in str(codec.thread_type) or "AUTO" in str(codec.thread_type)
    assert codec.thread_count == 8


@pytest.mark.parametrize("args", [(), (0.0, 1.0), (1.4, 2.2), (2.9, None), (9.0, None)])
def test_same_frames_as_the_plain_decode(clip, cpus, args):
    threaded = _outcome(clip, *args)
    cpus.setenv(SWITCH, "0")
    assert threaded == _outcome(clip, *args)


@pytest.mark.parametrize("kind", ["truncated", "a", "b", "c", "d"])
def test_damaged_clip_is_decoded_again_without_frame_threads(clip, cpus, codecs, tmp_path, kind):
    blob = bytearray(clip.read_bytes())
    if kind == "truncated":
        blob = blob[: int(len(blob) * 0.6)]
    else:
        rng = random.Random(kind)
        for _ in range(6):
            at = rng.randrange(int(len(blob) * 0.3), int(len(blob) * 0.9))
            blob[at : at + 16] = bytes(rng.randrange(256) for _ in range(16))
    path = tmp_path / "damaged.mp4"
    path.write_bytes(blob)
    threaded = _outcome(path)
    assert ["SLICE" in str(codec.thread_type) for codec in codecs] == [False, True]
    cpus.setenv(SWITCH, "0")
    # Not the pixels: concealed ones can differ between two plain decodes of a damaged clip.
    assert threaded[1:] == _outcome(path)[1:]


class _WorkerInfo:
    num_workers = 8


def test_threads_are_this_process_share_of_the_cpus(cpus):
    threads = vision_utils._pyav_decode_threads
    assert threads() == 8
    cpus.setenv("LOCAL_WORLD_SIZE", "8")
    assert threads() == 4
    cpus.setattr(torch.utils.data, "get_worker_info", lambda: _WorkerInfo)
    assert threads() == 1
    cpus.delenv("LOCAL_WORLD_SIZE")
    assert threads() == 4
    cpus.setenv(SWITCH, "0")
    assert threads() == 1


def test_map_processes_keep_the_plain_decode(cpus):
    cpus.setattr(multiprocessing, "parent_process", lambda: object())
    assert vision_utils._pyav_decode_threads() == 1


def _luma(path, threads):
    with av.open(path) as container:
        frames = vision_utils._pyav_frames(container, container.streams.video[0], threads)
        return [int(frame.to_ndarray()[: frame.height].sum()) for frame in frames]


class _Clips(torch.utils.data.Dataset):
    # No tensor work: once the parent has used OpenMP it does not survive a fork, with or without this decode.
    def __init__(self, path):
        self.path = path

    def __len__(self):
        return 6

    def __getitem__(self, index):
        threads = vision_utils._pyav_decode_threads()
        return threads, _luma(self.path, threads)


@pytest.mark.skipif(sys.platform != "linux", reason = "fork is the default start method on Linux only")
def test_forked_dataloader_workers_decode_after_the_parent_did(clip, cpus):
    want = _luma(str(clip), 8)
    loader = torch.utils.data.DataLoader(
        _Clips(str(clip)), batch_size = None, num_workers = 2, timeout = 60, multiprocessing_context = "fork",
        collate_fn = lambda item: item,
    )
    assert [list(item) for item in loader] == [[8, want]] * 6
