# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy
import os
import pickle
import subprocess
import sys
import types

import pytest
import torch

from unsloth_zoo.patching_utils import _muse_video_pool, _pool_muse_video, _use_muse_video_compression

try:
    from transformers import MuseGlimmerConfig
    from transformers.models.muse_glimmer import modeling_muse_glimmer as modeling
    from transformers.models.muse_glimmer.processing_muse_glimmer import MuseGlimmerProcessor
    from transformers.models.muse_glimmer.video_processing_muse_glimmer import MuseGlimmerVideoProcessor
except ImportError:
    modeling = None
needs_muse = pytest.mark.skipif(modeling is None, reason = "Transformers has no Muse Glimmer")
NATIVE = modeling is not None and hasattr(MuseGlimmerVideoProcessor, "video_compression_ratio")


def _model(ratio):
    config = MuseGlimmerConfig(
        text_config = dict(vocab_size = 128, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                           num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, pad_token_id = 0),
        vision_config = dict(hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
                             pos_emb_height = 32, pos_emb_width = 32, **({"video_compression_ratio": ratio} if ratio else {})),
        out_hidden_size = 64, projector_hidden_size = 24, image_token_id = 120, video_token_id = 121,
    )
    torch.manual_seed(0)
    return modeling.MuseGlimmerForConditionalGeneration(config).eval()


def _processor(ratio):
    """The two methods which are changed need nothing else of the processor."""
    video = MuseGlimmerVideoProcessor(**({"video_compression_ratio": ratio} if ratio else {}))
    processor = MuseGlimmerProcessor.__new__(MuseGlimmerProcessor)
    processor.video_processor = video
    processor.video_token, processor.video_start_token, processor.video_end_token, processor.video_sep_token = "V<>|"
    return processor


def _video(processor, height = 200, width = 330):
    out = processor.video_processor(
        [torch.randint(0, 255, (4, 3, height, width), dtype = torch.uint8)], do_sample_frames = False, return_tensors = "pt")
    meta = types.SimpleNamespace(fps = 2.0, timestamps = [0.0, 0.5, 1.0, 1.5])
    text = processor.replace_video_token({**out, "video_metadata": [meta]}, 0)
    return out["pixel_values_videos"], out["video_grid_thw"], text.count("V")


@pytest.fixture(autouse = True)
def _unpatched(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MUSE_VIDEO_COMPRESSION", raising = False)
    if modeling is None: return
    for cls, names in ((MuseGlimmerVideoProcessor, ("resize", "__reduce__")), (MuseGlimmerProcessor, ("replace_video_token",)),
                       (modeling.MuseGlimmerModel, ("get_video_features",))):
        for name in names: monkeypatch.setattr(cls, name, getattr(cls, name))


def _reference(features, grid, merge, pool):
    """One patch at a time: rows of merge x merge patches -> raster -> average -> rows."""
    dim, rows, start = features.shape[-1] // merge**2, [], 0
    for t, h, w in grid.tolist():
        for _ in range(t):
            raster = torch.zeros(h, w, dim)
            for i in range(h):
                for j in range(w):
                    row = features[start + (i // merge) * (w // merge) + j // merge].view(dim, merge**2)
                    raster[i, j] = row[:, (i % merge) * merge + j % merge]
            start += h * w // merge**2
            small = raster.view(h // pool, pool, w // pool, pool, dim).mean((1, 3))
            for i in range(0, h // pool, merge):
                for j in range(0, w // pool, merge):
                    rows.append(small[i : i + merge, j : j + merge].reshape(merge**2, dim).T.reshape(-1))
    return torch.stack(rows)


@pytest.mark.parametrize("merge, pool", [(2, 2), (2, 4), (1, 2), (3, 2)])
def test_pooling_is_the_average_of_each_block(merge, pool):
    side = merge * pool
    grid = torch.tensor([[2, side, 3 * side], [1, 2 * side, side]])
    features = torch.randn(int(grid.prod(-1).sum()) // merge**2, 5 * merge**2)
    out = _pool_muse_video(features, grid, merge, pool)
    assert [len(x) for x in out] == (grid.prod(-1) // (merge * pool) ** 2).tolist()
    torch.testing.assert_close(torch.cat(out), _reference(features, grid, merge, pool))
    assert _pool_muse_video(features.half(), grid, merge, pool)[0].dtype == torch.float16
    with pytest.raises(ValueError, match = "patches per side"):
        _pool_muse_video(features[: side * merge * 3 // merge**2], torch.tensor([[1, side, merge * 3 if pool != 3 else 2]]), merge, pool)


@needs_muse
@pytest.mark.parametrize("bare", [True, False])
def test_a_video_gets_one_token_per_compressed_feature(bare, monkeypatch):
    model, processor = _model(4), _processor(4)
    for _ in range(2): _use_muse_video_compression(model.model if bare else model, processor)
    pixels, grid, tokens = _video(processor)
    assert not (grid[:, 1:] % 4).any()
    out = model.model.get_video_features(pixels, grid)
    assert tokens == int(grid.prod()) // 16 == len(out.pooler_output[0]) == len(out.last_hidden_state)
    assert isinstance(model.model.get_video_features(pixels, grid, return_dict = False), tuple)
    ids = torch.tensor([[1, 2] + [121] * tokens + [3]])
    assert model(input_ids = ids, pixel_values_videos = pixels, video_grid_thw = grid).logits.isfinite().all()
    if NATIVE: return
    tower = model.model.vision_tower(pixel_values = pixels, grid_thw = grid).last_hidden_state
    torch.testing.assert_close(out.last_hidden_state, _reference(tower, grid, 2, 2))
    monkeypatch.setenv("UNSLOTH_MUSE_VIDEO_COMPRESSION", "0")
    pixels, grid, tokens = _video(processor)
    assert tokens == int(grid.prod()) // 4 == len(model.model.get_video_features(pixels, grid).pooler_output[0])


@needs_muse
def test_pictures_and_version_1_0_stay_the_same():
    old, processor = _model(None), _processor(None)
    pixels, grid, tokens = _video(processor)
    images = old.model.get_image_features(pixels, grid).pooler_output[0]
    methods = MuseGlimmerVideoProcessor.resize, modeling.MuseGlimmerModel.get_video_features
    _use_muse_video_compression(old, processor)
    assert methods == (MuseGlimmerVideoProcessor.resize, modeling.MuseGlimmerModel.get_video_features)
    new = _model(4)
    _use_muse_video_compression(new, _processor(4))
    again = _video(processor)
    assert torch.equal(again[1], grid) and again[2] == tokens == len(images)
    assert torch.equal(old.model.get_video_features(pixels, grid).pooler_output[0], images)
    assert torch.equal(new.model.get_image_features(pixels, grid).pooler_output[0], images)


@needs_muse
@pytest.mark.skipif(NATIVE, reason = "Transformers reads the setting itself")
def test_a_processor_without_the_setting_gets_it_from_the_model():
    model, processor = _model(4), _processor(None)
    _use_muse_video_compression(model, processor)
    assert processor.video_processor.video_compression_ratio == 4
    assert processor.video_processor.to_dict()["video_compression_ratio"] == 4


@needs_muse
def test_copies_and_new_processes_compress_too(tmp_path):
    processor = _processor(4)
    _use_muse_video_compression(_model(4), processor)
    video = processor.video_processor
    for other in (copy.copy(video), copy.deepcopy(video), pickle.loads(pickle.dumps(video))):
        assert type(other) is type(video) and other.to_dict() == video.to_dict() and other.__dict__ is not video.__dict__
    (tmp_path / "video.pkl").write_bytes(pickle.dumps(video))
    code = (
        "import pickle, sys, torch; v = pickle.load(open(sys.argv[1], 'rb'))\n"
        "x = v([torch.zeros(4, 3, 200, 330, dtype = torch.uint8)], do_sample_frames = False, return_tensors = 'pt')\n"
        "print('GRID', x['video_grid_thw'].tolist())"
    )
    run = subprocess.run([sys.executable, "-c", code, str(tmp_path / "video.pkl")], capture_output = True, text = True,
                         env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})
    assert f"GRID {_video(processor)[1].tolist()}" in run.stdout, run.stderr[-2000:]


def _fake_vllm(monkeypatch, source, processor = None):
    vllm_utils = pytest.importorskip("unsloth_zoo.vllm_utils")
    name = "vllm.model_executor.models"
    models = types.ModuleType(name)
    models.muse_glimmer = types.ModuleType(name + ".muse_glimmer")
    models.muse_glimmer.MuseGlimmerProcessingInfo = type("Info", (), {"get_hf_processor": lambda self, **kwargs: processor})
    for part in ("vllm", "vllm.model_executor"): monkeypatch.setitem(sys.modules, part, types.ModuleType(part))
    monkeypatch.setitem(sys.modules, name, models)
    monkeypatch.setattr(vllm_utils.inspect, "getsource", lambda module: source)
    return vllm_utils, models.muse_glimmer.MuseGlimmerProcessingInfo


@pytest.mark.parametrize("ratio, source, whole", [(4, "", True), (4, "video_compression_ratio", False), (1, "", False)])
def test_only_a_vllm_which_cannot_compress_keeps_whole_frames(ratio, source, whole, monkeypatch):
    processor = types.SimpleNamespace(video_processor = types.SimpleNamespace(video_compression_ratio = 4))
    vllm_utils, info = _fake_vllm(monkeypatch, source, processor)
    config = types.SimpleNamespace(
        model_type = "muse_glimmer", vision_config = types.SimpleNamespace(video_compression_ratio = ratio))
    for _ in range(2): assert vllm_utils.keep_muse_video_like_vllm(config) is whole
    assert _muse_video_pool(info().get_hf_processor().video_processor) == (1 if whole else 2)
    assert "UNSLOTH_MUSE_VIDEO_COMPRESSION" not in os.environ


@needs_muse
@pytest.mark.skipif(NATIVE, reason = "Transformers reads the setting itself")
def test_a_model_with_vllm_and_one_without_live_in_one_process(monkeypatch, tmp_path):
    engine, trained, plain = _processor(4), _processor(4), _processor(4)
    vllm_utils, info = _fake_vllm(monkeypatch, "", engine)
    with_vllm, without = _model(4), _model(4)
    with_vllm.vllm_engine = object()
    vllm_utils.keep_muse_video_like_vllm(with_vllm.config)
    _use_muse_video_compression(with_vllm, trained)
    before = _video(trained)
    _use_muse_video_compression(without, plain)
    engine = info().get_hf_processor()
    copied = copy.copy(trained)
    copied.video_processor = pickle.loads(pickle.dumps(trained.video_processor))
    for processor, model, pool in ((trained, with_vllm, 1), (engine, with_vllm, 1), (copied, with_vllm, 1), (plain, without, 2)):
        pixels, grid, tokens = _video(processor)
        assert tokens == int(grid.prod()) // (4 * pool**2) == len(model.model.get_video_features(pixels, grid).pooler_output[0])
        assert torch.equal(grid, before[1]) is (pool == 1)
    trained.video_processor.save_pretrained(tmp_path)
    loaded = MuseGlimmerVideoProcessor.from_pretrained(tmp_path)
    assert loaded.video_compression_ratio == 4 and _muse_video_pool(loaded) == 2
