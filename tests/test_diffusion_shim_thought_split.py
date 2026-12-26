# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

# The shim imports fastapi/uvicorn, which the CI [core] extras do not ship.
pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from unsloth_zoo.diffusion_studio.shim import (  # noqa: E402
    _marker_holdback,
    _split_thought_channels,
)



def test_no_markers_is_all_content():
    assert _split_thought_channels("Hello!") == ("", "Hello!")


def test_angle_brackets_without_markers_pass_through():
    text = "compare a < b | c > d and 1 << 2"
    assert _split_thought_channels(text) == ("", text)


def test_channel_dialect_splits():
    reasoning, content = _split_thought_channels(
        "<|channel>thought\nPlan: greet the user.\n<channel|>Hello! How can I help?"
    )
    assert reasoning == "Plan: greet the user."
    assert content == "Hello! How can I help?"


def test_think_dialect_splits():
    reasoning, content = _split_thought_channels(
        "<think>The user said hi.\nRespond politely.</think>Hi there!"
    )
    assert reasoning == "The user said hi.\nRespond politely."
    assert content == "Hi there!"


def test_unterminated_thought_is_all_reasoning():
    reasoning, content = _split_thought_channels("<think>still thinking...")
    assert reasoning == "still thinking..."
    assert content == ""


def test_multiple_blocks_and_mixed_dialects():
    reasoning, content = _split_thought_channels(
        "<think>A</think>x<|channel>thought\nB<channel|>y"
    )
    assert reasoning == "A\nB"
    assert content == "xy"


def test_marker_text_never_reaches_either_channel():
    for text in (
        "<|channel>thought\nT\n<channel|>C",
        "<think>T</think>C",
        "lead<think>T</think>tail",
    ):
        reasoning, content = _split_thought_channels(text)
        for fragment in ("<|channel>", "<channel|>", "<think>", "</think>"):
            assert fragment not in reasoning
            assert fragment not in content



def test_holdback_zero_when_no_partial_marker():
    assert _marker_holdback("plain text") == 0
    assert _marker_holdback("ends with full <think>") == 0


def test_holdback_covers_partial_markers():
    assert _marker_holdback("text<thi") == len("<thi")
    assert _marker_holdback("text<|channel>thoug") == len("<|channel>thoug")
    assert _marker_holdback("text</thin") == len("</thin")



def _stream(full):
    sent_reasoning = ""
    sent_content = ""
    out_reasoning = []
    out_content = []
    for cut in range(1, len(full) + 1):
        snapshot = full[:cut]
        done = cut == len(full)
        if done:
            reasoning, content = _split_thought_channels(snapshot)
        else:
            held = _marker_holdback(snapshot)
            safe = snapshot[: len(snapshot) - held] if held else snapshot
            reasoning, content = _split_thought_channels(safe)
        new_reasoning = reasoning[len(sent_reasoning):]
        if new_reasoning:
            out_reasoning.append(new_reasoning)
            sent_reasoning = reasoning
        new_content = content[len(sent_content):]
        if new_content:
            out_content.append(new_content)
            sent_content = content
    return "".join(out_reasoning), "".join(out_content)


@pytest.mark.parametrize(
    "full, expected_reasoning, expected_content",
    [
        (
            "<|channel>thought\nthink hard\n<channel|>The answer is 42.",
            "think hard",
            "The answer is 42.",
        ),
        ("<think>quick thought</think>Done.", "quick thought", "Done."),
        ("No thinking, straight answer.", "", "No thinking, straight answer."),
    ],
)
def test_streaming_every_chunk_boundary(full, expected_reasoning, expected_content):
    reasoning, content = _stream(full)
    assert reasoning == expected_reasoning
    assert content == expected_content
    for fragment in ("<|channel>", "<channel|>", "<think>", "</think>"):
        assert fragment not in reasoning
        assert fragment not in content


def test_streaming_preserves_literal_angle_text():
    full = "Use a < b and c | d; never a <thinko> typo."
    reasoning, content = _stream(full)
    assert reasoning == ""
    assert content == full
