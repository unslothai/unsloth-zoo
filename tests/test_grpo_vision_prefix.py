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

"""Image prompts on the GRPO PrefixGrouper stream: rows group by their images, every flat token keeps its
full-row rotary position, and each group brings its images once (CPU, no model weights)."""

from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo import grpo_vision_prefix as gvp

IMG, PAD = 9, 0
PATCH_DIM = 12


class _RopeModel(torch.nn.Module):
    """Stands in for the multimodal model: positions are a known function of (row, column)."""

    def __init__(self, merge = 2):
        super().__init__()
        self.language_model = torch.nn.Identity()
        self.config = SimpleNamespace(image_token_id = IMG)
        self.visual = SimpleNamespace(spatial_merge_size = merge)
        self.calls = []

    def get_rope_index(self, input_ids, mm_token_type_ids = None, image_grid_thw = None, video_grid_thw = None, attention_mask = None):
        self.calls.append((mm_token_type_ids.clone(), image_grid_thw.clone(), attention_mask.clone()))
        B, L = input_ids.shape
        base = torch.arange(B)[:, None] * 1000 + torch.arange(L)[None, :]
        return torch.stack([base, base + 100_000, base + 200_000]), None


def _vision(grids, seed = 0, counts = None):
    """pixel_values for images of the given (t, h, w) grids, one image per row unless counts is given."""
    g = torch.Generator().manual_seed(seed)
    grid = torch.tensor(grids, dtype = torch.long)
    pixels = torch.randn(int(grid.prod(-1).sum()), PATCH_DIM, generator = g)
    out = {"pixel_values": pixels, "image_grid_thw": grid}
    if counts is not None:
        out["num_images"] = torch.tensor(counts)
    return out


def _repeat_rows(vision, rows):
    """A batch whose row r holds the image of vision row rows[r] (one image per row)."""
    patches = vision["image_grid_thw"].prod(-1).tolist()
    starts = [sum(patches[:i]) for i in range(len(patches))]
    return {
        "pixel_values": torch.cat([vision["pixel_values"][starts[r] : starts[r] + patches[r]] for r in rows]),
        "image_grid_thw": vision["image_grid_thw"][rows],
    }


def test_row_key_follows_the_pixels():
    base = _vision([(1, 4, 4), (1, 4, 4), (1, 2, 8)])
    vision = _repeat_rows(base, [0, 0, 1, 1, 2, 0])
    assert gvp.grpo_vision_prefix_row_key(vision, 6).tolist() == [0, 0, 1, 1, 2, 0]
    # One changed value splits a row off.
    vision["pixel_values"][16 + 5, 3] += 1e-3
    assert gvp.grpo_vision_prefix_row_key(vision, 6).tolist() == [0, 1, 2, 2, 3, 0]


def test_row_key_same_pixels_other_grid():
    """Equal patch rows under another (h, w) are another image: the placeholders' positions differ."""
    pixels = torch.randn(16, PATCH_DIM, generator = torch.Generator().manual_seed(1))
    vision = {
        "pixel_values": torch.cat([pixels, pixels]),
        "image_grid_thw": torch.tensor([(1, 4, 4), (1, 2, 8)]),
    }
    assert gvp.grpo_vision_prefix_row_key(vision, 2).tolist() == [0, 1]


def test_row_key_fingerprint_collision_is_settled_by_equality():
    """Swapping two patch rows keeps every fingerprint sum; the exact comparison still tells them apart."""
    base = _vision([(1, 4, 4)])
    swapped = base["pixel_values"].clone()
    swapped[[1, 2]] = swapped[[2, 1]]  # neither row is in the every-7th-row sum
    vision = {
        "pixel_values": torch.cat([base["pixel_values"], swapped, base["pixel_values"]]),
        "image_grid_thw": base["image_grid_thw"].repeat(3, 1),
    }
    assert gvp.grpo_vision_prefix_row_key(vision, 3).tolist() == [0, 1, 0]


def test_row_key_multi_image_rows():
    base = _vision([(1, 2, 2), (1, 4, 2), (1, 2, 2)], seed = 2)
    a, b, c = base["pixel_values"][:4], base["pixel_values"][4:12], base["pixel_values"][12:]
    vision = {
        # rows: [a, b], [a, b], [a, c-as-second], [] (no image), [a, b]
        "pixel_values": torch.cat([a, b, a, b, a, c, a, b]),
        "image_grid_thw": torch.tensor([(1, 2, 2), (1, 4, 2)] * 2 + [(1, 2, 2), (1, 2, 2)] + [(1, 2, 2), (1, 4, 2)]),
        "num_images": [2, 2, 2, 0, 2],
    }
    assert gvp.grpo_vision_prefix_row_key(vision, 5).tolist() == [0, 0, 1, 2, 0]


def test_supported_only_for_plain_image_batches(monkeypatch):
    model = _RopeModel()
    vision = _repeat_rows(_vision([(1, 4, 4)]), [0, 0])
    assert gvp.grpo_vision_prefix_supported(model, vision, 2)
    for key in ("pixel_values_videos", "video_grid_thw", "token_type_ids", "pixel_attention_mask", "image_sizes"):
        assert not gvp.grpo_vision_prefix_supported(model, {**vision, key: torch.zeros(1)}, 2), key
    assert not gvp.grpo_vision_prefix_supported(model, {"pixel_values": vision["pixel_values"]}, 2)
    assert not gvp.grpo_vision_prefix_supported(model, {}, 2)
    # Image count that does not cover the rows, and a model without get_rope_index.
    assert not gvp.grpo_vision_prefix_supported(model, vision, 3)
    assert not gvp.grpo_vision_prefix_supported(torch.nn.Linear(2, 2), vision, 2)
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER_VISION", "0")
    assert not gvp.grpo_vision_prefix_supported(model, vision, 2)


def _batch():
    """Two prompts x two completions, rows shuffled; image tokens for a (1, 4, 4) grid merged 2x2 -> 4 tokens."""
    prompt = [5, IMG, IMG, IMG, IMG, 6]
    comps = [[11, 12], [13], [14, 15, 16], [17]]
    L = len(prompt) + 3
    ids = torch.full((4, L), PAD, dtype = torch.long)
    for r, c in enumerate(comps):
        ids[r, : len(prompt)] = torch.tensor(prompt)
        ids[r, len(prompt) : len(prompt) + len(c)] = torch.tensor(c)
    base = _vision([(1, 4, 4), (1, 4, 4)], seed = 3)
    order = [1, 0, 1, 0]  # rows 0 and 2 hold image 1, rows 1 and 3 image 0
    vision = _repeat_rows(base, order)
    # The stream a layout builder returns for groups {0, 2} and {1, 3}: prefix of rows 0 and 1, then each completion.
    src = []
    for rows in ([0, 2], [1, 3]):
        src += [(rows[0], c) for c in range(len(prompt))]
        for r in rows:
            src += [(r, len(prompt) + j) for j in range(len(comps[r]))]
    src_rows = torch.tensor([r for r, _ in src])
    src_cols = torch.tensor([c for _, c in src])
    layout = SimpleNamespace(
        src_rows = src_rows, src_cols = src_cols, prefix_rows = torch.tensor([0, 1]),
        flat_ids = ids[src_rows, src_cols].unsqueeze(0),
        position_ids = torch.arange(src_rows.numel()).unsqueeze(0) % 7,  # any per-segment text positions
    )
    return ids, vision, base, layout


def test_kwargs_positions_and_group_images():
    ids, vision, base, layout = _batch()
    model = _RopeModel()
    mask = ids != PAD
    kwargs = gvp.grpo_vision_prefix_kwargs(model, layout, ids, mask, vision)
    T = layout.src_rows.numel()
    pos = kwargs["position_ids"]
    assert pos.shape == (4, 1, T)
    # Row 0: the stream's own text positions. Rows 1-3: each token's full-row (t, h, w) position.
    assert torch.equal(pos[0, 0], layout.position_ids[0])
    full = layout.src_rows * 1000 + layout.src_cols
    for k in range(3):
        assert torch.equal(pos[1 + k, 0], full + 100_000 * k)
    # get_rope_index saw placeholders rebuilt from the ids, the whole batch's grids and the real-token mask.
    mm, grid, attn = model.calls[-1]
    assert torch.equal(mm.bool(), ids == IMG) and torch.equal(grid, vision["image_grid_thw"])
    assert torch.equal(attn.bool(), mask)
    # One image per group, in group order: row 0's (image 1), then row 1's (image 0).
    assert torch.equal(kwargs["pixel_values"], torch.cat([base["pixel_values"][16:], base["pixel_values"][:16]]))
    assert kwargs["image_grid_thw"].tolist() == [[1, 4, 4], [1, 4, 4]]
    # The stream's placeholders are exactly what those images fill.
    assert int((layout.flat_ids == IMG).sum()) == 2 * (16 // 4)


def test_kwargs_reject_a_stream_the_images_do_not_fill():
    ids, vision, base, layout = _batch()
    with pytest.raises(RuntimeError, match = "image tokens"):
        gvp.grpo_vision_prefix_kwargs(_RopeModel(merge = 1), layout, ids, ids != PAD, vision)


def test_kwargs_need_the_layout_source_map():
    ids, vision, base, layout = _batch()
    layout.src_rows = None  # a builder without the source map (older unsloth)
    with pytest.raises(RuntimeError, match = "source map"):
        gvp.grpo_vision_prefix_kwargs(_RopeModel(), layout, ids, ids != PAD, vision)


def test_verify_compares_stream_and_full_rows():
    """The first-use check scores the same targets on both forwards: equal logits -> 0, a shifted stream -> the shift."""
    ids, vision, base, layout = _batch()
    P, V = 6, 32
    group_row = {0: 0, 2: 0, 1: 1, 3: 1}  # row -> the row its prefix is stored from
    flat_of = {(r, c): i for i, (r, c) in enumerate(zip(layout.src_rows.tolist(), layout.src_cols.tolist()))}
    tgt = [(i, r, c) for (r, c), i in flat_of.items() if c >= P]
    # A completion's first token is predicted from its group's last prefix token, later ones from the previous token.
    pred = [flat_of[(group_row[r], P - 1)] if c == P else flat_of[(r, c - 1)] for _, r, c in tgt]
    layout.tgt_rows = torch.tensor([r for _, r, _ in tgt])
    layout.tgt_cols = torch.tensor([c for _, _, c in tgt])
    layout.tgt_flat = torch.tensor([i for i, _, _ in tgt])
    layout.tgt_pred = torch.tensor(pred)
    layout.prefix_seg_info = object()

    # Full-row logits; rows of one group agree over the prompt, as a causal model's do.
    table = torch.randn(4, ids.shape[1], V, generator = torch.Generator().manual_seed(4))
    for r, r0 in group_row.items():
        table[r, :P] = table[r0, :P]

    class _Model(_RopeModel):
        shift = 0.0

        def forward(self, input_ids = None, prefix_seg_info = None, logits_to_keep = None, **kwargs):
            if prefix_seg_info is not None:
                # Each stream token carries the logits of the full-row slot it came from.
                out = table[layout.src_rows, layout.src_cols].unsqueeze(0).clone()
                out[..., 0] += self.shift
                assert kwargs["pixel_values"].shape[0] == 32 and kwargs["position_ids"].shape[0] == 4
                return SimpleNamespace(logits = out)
            lo = int((ids == input_ids[0]).all(-1).nonzero()[0])
            assert kwargs["pixel_values"].shape[0] == 16 * input_ids.shape[0]
            return SimpleNamespace(logits = table[lo : lo + input_ids.shape[0], -logits_to_keep:])

    def score(h, target):
        return torch.log_softmax(h.float(), -1).gather(-1, target.unsqueeze(-1)).squeeze(-1)

    model = _Model()
    layout.forward_kwargs = gvp.grpo_vision_prefix_kwargs(model, layout, ids, ids != PAD, vision)
    for chunk in (1, 2, 4):
        dmax, dmean = gvp.grpo_vision_prefix_verify(model, layout, ids, ids != PAD, vision, 3, chunk, score)
        assert dmax < 1e-6 and dmean < 1e-6, chunk
    model.shift = 2.0
    dmax, dmean = gvp.grpo_vision_prefix_verify(model, layout, ids, ids != PAD, vision, 3, 2, score)
    assert dmax > 1e-3 and 0 < dmean <= dmax


def test_layout_keys_rows_on_images_and_carries_the_forward_kwargs():
    ids, vision, base, layout = _batch()
    layout.signature = ("pg", False, False)
    model, calls = _RopeModel(), []

    def build(input_ids, logits_to_keep, pad_id, num_generations, left_pad, *, max_segment_cap = None,
              real_mask = None, row_key = None):
        calls.append((left_pad, real_mask, row_key, max_segment_cap))
        return layout

    got = gvp.grpo_vision_prefix_layout(model, build, ids, ids != PAD, vision, 3, PAD, 2, max_segment_cap = 9)
    assert got is layout and got.signature == ("vision", "pg", False, False)
    left_pad, real_mask, row_key, cap = calls[0]
    # Rows are never left-packed, pads are told apart by the mask, and rows 0/2 and 1/3 hold the same image.
    assert left_pad.tolist() == [0, 0, 0, 0] and torch.equal(real_mask, ids != PAD) and cap == 9
    assert row_key[0] == row_key[2] != row_key[1] == row_key[3]
    assert got.forward_kwargs["position_ids"].shape == (4, 1, layout.src_rows.numel())
    assert torch.equal(got.forward_kwargs["pixel_values"], base["pixel_values"][[*range(16, 32), *range(16)]])
    # A batch the builder declines stays on the full-row forward.
    assert gvp.grpo_vision_prefix_layout(model, lambda *a, **k: None, ids, ids != PAD, vision, 3, PAD, 2) is None


def test_layout_asks_the_dedup_to_pair_a_lone_image(monkeypatch):
    from unsloth_zoo import vision_dedup

    ids, vision, base, layout = _batch()
    layout.signature = ("pg", False, False)
    build = lambda *a, **k: layout  # noqa: E731
    # Dedup switched off or not installed: there is no paired call to match.
    model = _RopeModel()
    model.__dict__[vision_dedup._INSTALLED] = True  # as install_image_dedup leaves the tower's owner
    monkeypatch.setenv("UNSLOTH_GRPO_IMAGE_DEDUP", "0")
    gvp.grpo_vision_prefix_layout(model, build, ids, ids != PAD, vision, 3, PAD, 2)
    assert not model.__dict__.get(vision_dedup._PAIR_LONE, False)
    monkeypatch.delenv("UNSLOTH_GRPO_IMAGE_DEDUP")
    bare = _RopeModel()
    gvp.grpo_vision_prefix_layout(bare, build, ids, ids != PAD, vision, 3, PAD, 2)
    assert not bare.__dict__.get(vision_dedup._PAIR_LONE, False)
    # Installed and on: the tower's owner is told once.
    layout.signature = ("pg", False, False)
    gvp.grpo_vision_prefix_layout(model, build, ids, ids != PAD, vision, 3, PAD, 2)
    assert model.__dict__[vision_dedup._PAIR_LONE] is True


def test_record_trust_and_kill():
    model = torch.nn.Linear(1, 1)
    layout = SimpleNamespace(
        signature = ("vision", "pg", False, False), flat_ids = torch.zeros(1, 3000, dtype = torch.long),
        position_ids = torch.tensor([[0, 5, 600]]),
    )
    assert gvp.grpo_vision_prefix_record(model, layout, 0.1, 0.7, 1.5) is True
    assert model._unsloth_prefix_grouper_grad_verified == {layout.signature: (4096, 1024)}
    # At the kill level: unsafe for good.
    assert gvp.grpo_vision_prefix_record(model, layout, 1.6, 0.7, 1.5) is False
    assert layout.signature in model._unsloth_prefix_grouper_grad_unsafe


def test_record_gives_up_a_signature_that_stays_borderline():
    """Between tol_ok and tol_kill the batch falls back and rechecks, up to _BORDERLINE_TRIES times in a row."""
    model = torch.nn.Linear(1, 1)
    layout = SimpleNamespace(
        signature = ("vision", "pg", False, False), flat_ids = torch.zeros(1, 3000, dtype = torch.long),
        position_ids = torch.tensor([[0, 5, 600]]),
    )
    record = lambda diff, **kw: gvp.grpo_vision_prefix_record(model, layout, diff, 0.7, 1.5, **kw)
    assert record(0.9) is False and record(0.8) is False
    assert getattr(model, "_unsloth_prefix_grouper_grad_unsafe", None) is None
    # A pass in between starts the count again.
    assert record(0.3) is True
    for _ in range(gvp._BORDERLINE_TRIES - 1):
        assert record(0.9) is False
        assert getattr(model, "_unsloth_prefix_grouper_grad_unsafe", None) is None
    assert record(0.9) is False
    assert layout.signature in model._unsloth_prefix_grouper_grad_unsafe

    # The scorer never kills a signature it already verified: a later mismatch there is a 16-bit tail.
    scorer = torch.nn.Linear(1, 1)
    record = lambda diff: gvp.grpo_vision_prefix_record(scorer, layout, diff, 0.7, 1.5, kind = "nograd")
    assert record(0.2) is True
    for _ in range(gvp._BORDERLINE_TRIES + 1):
        assert record(2.0) is False
    assert getattr(scorer, "_unsloth_prefix_grouper_nograd_unsafe", None) is None


def test_first_use_check_resets_the_inference_stance():
    """The no-grad check drops an eager_on_recompile stance Unsloth owns; a stance the user set stays."""
    eval_frame = pytest.importorskip("torch._dynamo.eval_frame")
    if not hasattr(eval_frame, "_stance") or not hasattr(torch.compiler, "set_stance"):
        pytest.skip("this torch has no Dynamo stance")
    from unsloth_zoo.temporary_patches.utils import (
        UNSLOTH_EAGER_STANCE_OWNED,
        UNSLOTH_INFERENCE_RUNS,
        unsloth_claim_eager_stance,
    )

    owned, runs = list(UNSLOTH_EAGER_STANCE_OWNED), UNSLOTH_INFERENCE_RUNS[0]
    try:
        torch.compiler.set_stance("default")
        previous = eval_frame._stance
        torch.compiler.set_stance("eager_on_recompile")
        unsloth_claim_eager_stance(eval_frame._stance, previous)
        UNSLOTH_INFERENCE_RUNS[0] = 3
        gvp._training_stance()
        assert eval_frame._stance.stance == "default"
        assert UNSLOTH_INFERENCE_RUNS[0] == 0

        gvp._training_stance()  # already default: nothing to do
        assert eval_frame._stance.stance == "default"

        UNSLOTH_EAGER_STANCE_OWNED[:] = []
        torch.compiler.set_stance("eager_on_recompile")  # the user's own choice
        UNSLOTH_INFERENCE_RUNS[0] = 3
        gvp._training_stance()
        assert eval_frame._stance.stance == "eager_on_recompile"
        assert UNSLOTH_INFERENCE_RUNS[0] == 3
    finally:
        torch.compiler.set_stance("default")
        UNSLOTH_EAGER_STANCE_OWNED[:] = owned
        UNSLOTH_INFERENCE_RUNS[0] = runs
