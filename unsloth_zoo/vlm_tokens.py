# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Placeholder tokens masked from the loss, shared by CUDA and MLX: import neither torch nor mlx here."""

__all__ = [
    "IMAGE_TOKENS",
    "AUDIO_TOKENS",
    "VLM_PLACEHOLDER_TOKENS",
]

IMAGE_TOKENS = [
    "<|image|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<image>",
    "</image>",
    "[IMG]",
    "[IMG_BREAK]",
    "[IMG_END]",
    "<image_soft_token>",
    "<start_of_image>",
    "<end_of_image>",
    "<|image>",
    "<image|>",
    "<|video|>",
    "<|START_OF_IMG|>",
    "<|END_OF_IMG|>",
    "<|IMG_LINE_BREAK|>",
    "<|IMG_PATCH|>",
    "<img>",
    "</img>",
    "<IMG_CONTEXT>",
    "<video>",
    "<|IMAGE|>",
    "<|VIDEO|>",
    "<|vision_bos|>",
    "<|vision_eos|>",
    "<|media_begin|>",
    "<|media_content|>",
    "<|media_pad|>",
    "<|media_end|>",
    "<im_start>",
    "<im_end>",
    "<im_patch>",
    "<im_col>",
    "<low_res_im_start>",
    "<im_low>",
    "<frame_start>",
    "<frame_end>",
]

AUDIO_TOKENS = [
    "<|audio|>",
    "<|audio>",
    "<audio|>",
    "<audio_soft_token>",
    "<start_of_audio>",
    "<end_of_audio>",
    "<so_embedding>",     # Nemotron Nano Omni (sound)
    "<so_start>",
    "<so_end>",
    "<|AUDIO|>",
    "<|audio_bos|>",
    "<|audio_eos|>",
]

VLM_PLACEHOLDER_TOKENS = IMAGE_TOKENS + AUDIO_TOKENS
