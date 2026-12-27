# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""An Apple Silicon MLX install has neither torchvision nor PyAV, only opencv-python."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from unsloth_zoo import vision_utils  # noqa: E402

FRAMES = 30


def _frame(i):
    pixels = np.zeros((32, 32, 3), dtype = np.uint8)
    pixels[..., 0] = i * 8  # red ramps, so BGR/RGB order and frame order are both visible
    return pixels


@pytest.fixture
def clip(tmp_path):
    path = str(tmp_path / "clip.mp4")
    try:
        import av
    except ImportError:
        cv2 = pytest.importorskip("cv2")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 32))
        for i in range(FRAMES):
            writer.write(cv2.cvtColor(_frame(i), cv2.COLOR_RGB2BGR))
        writer.release()
        return path
    with av.open(path, "w") as container:
        stream = container.add_stream("mpeg4", rate = 10)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(FRAMES):
            for packet in stream.encode(av.VideoFrame.from_ndarray(_frame(i), format = "rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.fixture
def backends(monkeypatch):
    """Pretend only the named modules are importable; decord and torchcodec never are."""
    def install(*present, read_video = False):
        monkeypatch.setattr(vision_utils, "FORCE_UNSLOTH_VIDEO_READER", None)
        monkeypatch.setattr(vision_utils, "is_decord_available", lambda: False)
        monkeypatch.setattr(vision_utils, "is_torchcodec_available", lambda: False)
        monkeypatch.setattr(vision_utils, "_module_available", lambda name: name in present)
        monkeypatch.setattr(vision_utils, "HAS_TORCHVISION", "torchvision" in present)
        monkeypatch.setattr(vision_utils, "_torchvision_read_video", lambda: (lambda *a, **k: None) if read_video else None)
        vision_utils.get_video_reader_backend.cache_clear()
    yield install
    vision_utils.get_video_reader_backend.cache_clear()


@pytest.mark.parametrize("present,read_video,expected", [
    (("torchvision", "av", "cv2"), True, "torchvision"),
    (("torchvision", "cv2"), True, "cv2"),
    (("torchvision",), True, "torchvision"),
    (("torchvision", "av", "cv2"), False, "pyav"),
    (("cv2",), False, "cv2"),
    (("av",), False, "pyav"),
    (("torchvision",), False, "torchvision"),
])
def test_backend_selection_only_widens(backends, present, read_video, expected):
    backends(*present, read_video = read_video)
    assert vision_utils.get_video_reader_backend() == expected


def test_no_backend_names_every_option(backends):
    backends()
    with pytest.raises(ValueError, match = "opencv-python"):
        vision_utils.get_video_reader_backend()


def test_torchvision_without_read_video_decodes_through_pyav(monkeypatch, clip):
    pytest.importorskip("av")
    monkeypatch.setattr(vision_utils, "_torchvision_read_video", lambda: None)
    video, sample_fps = vision_utils._read_video_torchvision({"video": clip, "nframes": 4})
    assert tuple(video.shape) == (4, 3, 32, 32) and sample_fps > 0


def test_cv2_reader_matches_pyav_frames(monkeypatch, clip):
    pytest.importorskip("cv2")
    pytest.importorskip("av")
    monkeypatch.setattr(vision_utils, "_torchvision_read_video", lambda: None)
    ele = {"video": clip, "nframes": 6}
    want, want_fps = vision_utils._read_video_torchvision(ele)
    got, got_fps = vision_utils._read_video_cv2(ele)
    assert got.dtype == torch.uint8 and got.shape == want.shape
    assert got_fps == pytest.approx(want_fps)
    assert (got[:, 0].float().mean((1, 2)) - want[:, 0].float().mean((1, 2))).abs().max() < 4
    assert got[:, 0].float().mean() > got[:, 2].float().mean() + 20
    assert torch.all(got[1:, 0].float().mean((1, 2)) > got[:-1, 0].float().mean((1, 2)))


def test_cv2_reader_rgb_frames_in_order(clip):
    pytest.importorskip("cv2")
    video, fps = vision_utils._read_video_cv2({"video": clip, "nframes": 6})
    red = video[:, 0].float().mean((1, 2))
    assert tuple(video.shape) == (6, 3, 32, 32) and video.dtype == torch.uint8 and fps > 0
    assert torch.all(red[1:] > red[:-1]) and red.mean() > video[:, 2].float().mean() + 20


def test_cv2_reader_honours_time_range(clip):
    pytest.importorskip("cv2")
    video, _ = vision_utils._read_video_cv2({"video": clip, "video_start": 1.0, "video_end": 2.0, "nframes": 4})
    red = video[:, 0].float().mean((1, 2))
    assert len(video) == 4 and red.min() >= 8 * 9 and red.max() <= 8 * 21


def test_cv2_reader_resamples_when_frame_count_overstates(monkeypatch, clip):
    cv2 = pytest.importorskip("cv2")
    real = cv2.VideoCapture

    class Overstated:
        def __init__(self, path):
            self._cap = real(path)

        def get(self, prop):
            return FRAMES * 3 if prop == cv2.CAP_PROP_FRAME_COUNT else self._cap.get(prop)

        def __getattr__(self, name):
            return getattr(self._cap, name)

    monkeypatch.setattr(cv2, "VideoCapture", Overstated)
    video, _ = vision_utils._read_video_cv2({"video": clip, "nframes": 8})
    assert len(video) == 8


@pytest.mark.parametrize("reported", [0, -1])
def test_cv2_reader_counts_frames_when_the_container_has_no_count(monkeypatch, clip, reported):
    cv2 = pytest.importorskip("cv2")
    real = cv2.VideoCapture

    class Unindexed:
        def __init__(self, path):
            self._cap = real(path)

        def get(self, prop):
            return reported if prop == cv2.CAP_PROP_FRAME_COUNT else self._cap.get(prop)

        def __getattr__(self, name):
            return getattr(self._cap, name)

    monkeypatch.setattr(cv2, "VideoCapture", Unindexed)
    video, _ = vision_utils._read_video_cv2({"video": clip, "nframes": 6})
    red = video[:, 0].float().mean((1, 2))
    assert len(video) == 6 and red[-1] > 8 * (FRAMES - 3)


def test_cv2_reader_resamples_when_frame_count_understates(monkeypatch, clip):
    cv2 = pytest.importorskip("cv2")
    real = cv2.VideoCapture

    class Understated:
        def __init__(self, path):
            self._cap = real(path)

        def get(self, prop):
            return FRAMES // 3 if prop == cv2.CAP_PROP_FRAME_COUNT else self._cap.get(prop)

        def __getattr__(self, name):
            return getattr(self._cap, name)

    monkeypatch.setattr(cv2, "VideoCapture", Understated)
    video, _ = vision_utils._read_video_cv2({"video": clip, "nframes": 4})
    red = video[:, 0].float().mean((1, 2))
    assert len(video) == 4 and red[-1] > 8 * (FRAMES - 3)


@pytest.mark.parametrize("ele", [{"nframes": 16}, {"video_start": 1.5, "video_end": 2.5, "nframes": 4}])
def test_cv2_reader_recounts_before_rejecting_against_an_understated_count(monkeypatch, clip, ele):
    cv2 = pytest.importorskip("cv2")
    real = cv2.VideoCapture

    class Understated:
        def __init__(self, path):
            self._cap = real(path)

        def get(self, prop):
            return FRAMES // 3 if prop == cv2.CAP_PROP_FRAME_COUNT else self._cap.get(prop)

        def __getattr__(self, name):
            return getattr(self._cap, name)

    monkeypatch.setattr(cv2, "VideoCapture", Understated)
    video, _ = vision_utils._read_video_cv2({"video": clip, **ele})
    assert len(video) == ele["nframes"]


def test_cv2_reader_still_rejects_a_truly_invalid_request(clip):
    pytest.importorskip("cv2")
    with pytest.raises(ValueError, match = "nframes should in interval"):
        vision_utils._read_video_cv2({"video": clip, "nframes": FRAMES * 4})


def test_fetch_video_through_cv2_only(backends, monkeypatch, clip):
    pytest.importorskip("cv2")
    backends("cv2")
    # No torchvision module at all, so the resize must not touch it either.
    monkeypatch.delattr(vision_utils, "transforms", raising = False)
    frames, fps = vision_utils.fetch_video({"video": clip, "nframes": 4}, return_video_sample_fps = True)
    assert frames.shape[0] == 4 and fps > 0


def test_failed_backend_without_a_fallback_raises_its_own_error(backends, monkeypatch, clip):
    backends("cv2")

    def broken(ele):
        raise RuntimeError("cv2 exploded")

    monkeypatch.setitem(vision_utils.VIDEO_READER_BACKENDS, "cv2", broken)
    with pytest.raises(RuntimeError, match = "cv2 exploded"):
        vision_utils.fetch_video({"video": clip})


def test_resize_without_torchvision_matches_torchvision(monkeypatch):
    pytest.importorskip("torchvision")
    video = torch.randint(0, 256, (3, 3, 37, 53), dtype = torch.uint8, generator = torch.Generator().manual_seed(0))
    want = vision_utils._resize_video(video, 28, 56)
    monkeypatch.setattr(vision_utils, "HAS_TORCHVISION", False)
    got = vision_utils._resize_video(video, 28, 56)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert torch.equal(got, want)


def _video_processor(**attributes):
    from transformers.video_processing_utils import BaseVideoProcessor

    video_processor = type("VideoProcessor", (), {"sample_frames": BaseVideoProcessor.sample_frames})()
    video_processor.__dict__.update(attributes)
    return SimpleNamespace(video_processor = video_processor)


@pytest.mark.parametrize("hints, start", [
    ({}, 0), ({"nframes": 4}, 0), ({"nframes": 4, "video_start": 1.0, "video_end": 2.5}, 10),
])
@pytest.mark.parametrize("attributes", [
    {}, {"do_sample_frames": True, "num_frames": 3},
], ids = ["takes the clip as it is", "fixed count (Gemma 4)"])
@pytest.mark.parametrize("reader, module", [("_read_video_cv2", "cv2"), ("_read_video_torchvision", "av")])
def test_the_times_written_next_to_the_frames_are_true(monkeypatch, clip, reader, module, attributes, hints, start):
    pytest.importorskip(module)
    monkeypatch.setattr(vision_utils, "_torchvision_read_video", lambda: None)
    monkeypatch.setattr(vision_utils, "_PROCESSOR_TAKES_VIDEO_METADATA", True)
    monkeypatch.setattr(vision_utils, "_VIDEO_RATE_FROM_METADATA", True)
    read = getattr(vision_utils, reader)
    every_frame, _ = read({"video": clip, "nframes": FRAMES})
    video, rate = read({"video": clip, **hints})
    ((video,),), kwargs = vision_utils.video_processor_kwargs(_video_processor(**attributes), [[video]], [rate])
    metadata, = kwargs["video_metadata"]
    # Processors write frames_indices / fps into the prompt: the 10 fps file must show that frame at that time.
    written = torch.tensor(metadata["frames_indices"]) / metadata["fps"]
    assert torch.equal(every_frame[start + (written * 10).round().long()], video)
    if not attributes:  # Qwen2.5-VL reads the rate from these three, as before
        assert len(metadata["frames_indices"]) / metadata["total_num_frames"] * metadata["fps"] == pytest.approx(rate)


@pytest.mark.parametrize("hints", [{}, {"nframes": 4}, {"nframes": 4, "video_start": 1.0, "video_end": 2.9}])
@pytest.mark.parametrize("module, name", [("qwen3_vl", "Qwen3VLVideoProcessor"), ("glm4v", "Glm4vVideoProcessor"), (None, None)],
                         ids = ["Qwen3-VL", "GLM-4V", "takes every second frame"])
def test_a_processor_that_samples_again_gets_its_own_frames_and_their_true_times(monkeypatch, clip, module, name, hints):
    pytest.importorskip("cv2")
    monkeypatch.setattr(vision_utils, "_PROCESSOR_TAKES_VIDEO_METADATA", True)
    monkeypatch.setattr(vision_utils, "_VIDEO_RATE_FROM_METADATA", True)
    if module is None:
        processor = _video_processor(do_sample_frames = True, fps = 2)
        type(processor.video_processor).sample_frames = lambda self, metadata, fps = None: range(0, metadata.total_num_frames, 2)
    else:
        pytest.importorskip("torchvision")
        module = pytest.importorskip(f"transformers.models.{module}.video_processing_{module}")
        processor = SimpleNamespace(video_processor = getattr(module, name)())
    every_frame, _ = vision_utils._read_video_cv2({"video": clip, "nframes": FRAMES})
    read, rate = vision_utils._read_video_cv2({"video": clip, **hints})
    ((video,),), kwargs = vision_utils.video_processor_kwargs(processor, [[read]], [rate])
    metadata, = kwargs["video_metadata"]
    start = int(hints.get("video_start", 0) * 10)
    written = torch.tensor(metadata["frames_indices"]) / metadata["fps"]
    assert torch.equal(every_frame[start + (written * 10).round().long()], video)
    assert torch.equal(video, read[::2] if module is None else read)
    assert kwargs["do_sample_frames"] is False


def test_a_sampler_that_cannot_be_asked_still_samples_by_the_average_rate(monkeypatch, clip):
    pytest.importorskip("cv2")
    monkeypatch.setattr(vision_utils, "_PROCESSOR_TAKES_VIDEO_METADATA", True)
    monkeypatch.setattr(vision_utils, "_VIDEO_RATE_FROM_METADATA", True)
    processor = _video_processor(do_sample_frames = True, fps = 2)
    type(processor.video_processor).sample_frames = lambda self, metadata, needed: None
    video, rate = vision_utils._read_video_cv2({"video": clip})
    ((same,),), kwargs = vision_utils.video_processor_kwargs(processor, [[video]], [rate])
    metadata, = kwargs["video_metadata"]
    assert same is video and "do_sample_frames" not in kwargs
    assert metadata["fps"] == rate and metadata["frames_indices"] == list(range(len(video)))
