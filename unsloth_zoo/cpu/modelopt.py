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

"""NVIDIA ModelOpt FP8 / NVFP4 checkpoints on CPU: each weight is decoded while transformers reads it, one tensor at a time.

transformers has no ModelOpt quantizer, so it copied the stored codes into plain layers without their scales. Decoding under
the checkpoint's own tensor names keeps every rename and expert fusion transformers does afterwards."""

import contextlib
import json
import os
import re
import threading

import torch

__all__ = ["modelopt_format", "decode_modelopt_weights", "drop_modelopt_quantization_config"]

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_COMPANIONS = (".weight_scale_2", ".weight_scale", ".input_scale", ".output_scale")
# KV cache scales sit on the projection or on the attention module; no 16-bit model has them.
_KV_CACHE_SCALE = re.compile(r"\.[qkv]_scale$")
_LOCK = threading.RLock()
_ACTIVE = {"loads": 0, "restore": None}


def _as_dict(quant):
    if hasattr(quant, "to_dict"):
        quant = quant.to_dict()
    return quant if isinstance(quant, dict) else {}


def _algo(quant):
    nested = _as_dict(quant.get("quantization"))
    return str(quant.get("quant_algo") or nested.get("quant_algo") or "quantized")


def modelopt_format(model_name, config = None, **hub_kwargs):
    """"FP8", "NVFP4", ... of a ModelOpt checkpoint, else None. Older exports (nvidia/Llama-3.1-8B-Instruct-FP8) name it only
    in hf_quant_config.json. `config`: the one the load uses."""
    try:
        if config is None or isinstance(config, (str, os.PathLike)):
            from transformers import PretrainedConfig
            config, _ = PretrainedConfig.get_config_dict(config or model_name, **hub_kwargs)
        commit = config.get("_commit_hash") if isinstance(config, dict) else getattr(config, "_commit_hash", None)
        if not isinstance(config, dict):
            config = config.to_dict()
        for holder in (config, _as_dict(config.get("text_config"))):
            quant = _as_dict(holder.get("quantization_config"))
            if quant:
                return _algo(quant) if str(quant.get("quant_method", "")).lower() == "modelopt" else None
        from transformers.utils import cached_file
        # With the commit known, a repo without this file is asked only once: the cache remembers it.
        path = cached_file(
            model_name, "hf_quant_config.json", _commit_hash = commit, _raise_exceptions_for_missing_entries = False,
            _raise_exceptions_for_connection_errors = False, _raise_exceptions_for_gated_repo = False, **hub_kwargs,
        )
        if path is None:
            return None
        with open(path, encoding = "utf-8") as f:
            quant = json.load(f)
        return _algo(quant) if str(_as_dict(quant.get("producer")).get("name", "")).lower() == "modelopt" else None
    except Exception:
        return None


def drop_modelopt_quantization_config(model):
    """The weights are 16-bit now: a kept entry would make a saved copy load as quantized."""
    config = getattr(model, "config", None)
    for holder in (config, getattr(config, "text_config", None)):
        quant = getattr(holder, "quantization_config", None)
        if quant is not None and str(_as_dict(quant).get("quant_method", "")).lower() == "modelopt":
            del holder.quantization_config


def _decode_fp8(codes, scale):
    """float32 weight from float8_e4m3fn codes and one scale per tensor, per row or per block."""
    out, scale = codes.to(torch.float32), scale.to(torch.float32)
    if scale.numel() == 1:
        return out.mul_(scale.reshape(()))
    if scale.dim() == 1 and scale.shape[0] == out.shape[0]:
        return out.mul_(scale.view(-1, *[1] * (out.dim() - 1)))
    if scale.dim() == out.dim() == 2 and all(n % s == 0 for n, s in zip(out.shape, scale.shape)):
        rows, cols = (n // s for n, s in zip(out.shape, scale.shape))
        blocks = out.view(scale.shape[0], rows, scale.shape[1], cols)
        blocks.mul_(scale.view(scale.shape[0], 1, scale.shape[1], 1))
        return out
    return None


def _decode_nvfp4(codes, scale, scale_2):
    """float32 weight from two E2M1 codes per byte (low one first) and one FP8 scale per 16 columns."""
    if tuple(scale.shape) != (*codes.shape[:-1], codes.shape[-1] // 8) or scale_2.numel() != 1:
        return None
    lut = torch.tensor([*_E2M1, *(-v for v in _E2M1)], dtype = torch.float32)
    out = lut[torch.stack((codes & 15, codes >> 4), -1).flatten().int()]
    out = out.view(*scale.shape, 16).mul_((scale.to(torch.float32) * scale_2.to(torch.float32).reshape(())).unsqueeze(-1))
    return out.view(*codes.shape[:-1], codes.shape[-1] * 2)


class _Folder:
    """Headers of all shards: a scale is often in another shard than its weight."""

    def __init__(self, path, opener):
        self.opener, self.files, self.tensors = opener, {}, {}
        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, encoding = "utf-8") as f:
                names = sorted(set(json.load(f)["weight_map"].values()))
        else:
            names = sorted(n for n in os.listdir(path) if n.endswith(".safetensors"))
        for name in names:
            file = os.path.join(path, name)
            with open(file, "rb") as f:
                header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            header.pop("__metadata__", None)
            self.tensors.update({key: (file, info["dtype"], info["shape"]) for key, info in header.items()})

    def dtype(self, key):
        return self.tensors.get(key, (None, None, None))[1]

    def read(self, key):
        file = self.tensors[key][0]
        with _LOCK:
            if file not in self.files:
                self.files[file] = self.opener(file, framework = "pt", device = "cpu")
            handle = self.files[file]
        return handle.get_tensor(key)

    def is_stored(self, key):
        """Whether `key` is a weight stored as codes."""
        return key.endswith(".weight") and (
            str(self.dtype(key)).startswith("F8_")
            or key + "_scale" in self.tensors and self.dtype(key) not in ("BF16", "F16", "F32", "F64")
        )

    def is_companion(self, key):
        if _KV_CACHE_SCALE.search(key):
            return all(n == 1 for n in self.tensors[key][2])
        return any(key.endswith(s) and self.is_stored(key[: -len(s)] + ".weight") for s in _COMPANIONS)

    def shape(self, key):
        shape = list(self.tensors[key][2])
        if self.dtype(key) == "U8":
            shape[-1] *= 2
        return shape

    def decode(self, key):
        stored, scale, out = self.dtype(key), self.dtype(key + "_scale"), None
        if stored == "F8_E4M3" and scale is not None:
            out = _decode_fp8(self.read(key), self.read(key + "_scale"))
        elif stored == "U8" and scale == "F8_E4M3" and key + "_scale_2" in self.tensors:
            out = _decode_nvfp4(self.read(key), self.read(key + "_scale"), self.read(key + "_scale_2"))
        if out is None:
            raise RuntimeError(
                f"Unsloth: `{key}` is stored as {stored} {self.tensors[key][2]} with a {scale} scale, which cannot be decoded "
                "on CPU. Nothing was loaded. Load a 16-bit or bitsandbytes 4-bit version of this model instead."
            )
        return out


class _DecodedSlice:
    def __init__(self, folder, key):
        self.folder, self.key = folder, key

    def get_dtype(self):
        return "F32"

    def get_shape(self):
        return self.folder.shape(self.key)

    def __getitem__(self, index):
        return self.folder.decode(self.key)[index]


class _DecodedFile:
    """A safetensors file whose stored weights read as float32 and whose scales are not listed."""

    def __init__(self, handle, folder):
        self._handle, self._folder = handle, folder

    def __getattr__(self, name):
        return getattr(self._handle, name)

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, *args):
        return self._handle.__exit__(*args)

    def keys(self):
        return [key for key in self._handle.keys() if not self._folder.is_companion(key)]

    def offset_keys(self):
        return [key for key in self._handle.offset_keys() if not self._folder.is_companion(key)]

    def get_slice(self, key):
        return _DecodedSlice(self._folder, key) if self._folder.is_stored(key) else self._handle.get_slice(key)

    def get_tensor(self, key):
        return self._folder.decode(key) if self._folder.is_stored(key) else self._handle.get_tensor(key)


def _install():
    from transformers import modeling_utils

    original, folders = modeling_utils.safe_open, {}
    original_shards = modeling_utils.get_checkpoint_shard_files

    def folder_of(filename):
        """None for a checkpoint of another format, which another thread may load at the same time."""
        path = os.path.dirname(os.path.abspath(os.fspath(filename)))
        with _LOCK:
            if path not in folders:
                folders[path] = _Folder(path, original) if modelopt_format(path) is not None else None
            return folders[path]

    def safe_open(filename, *args, **kwargs):
        handle, folder = original(filename, *args, **kwargs), folder_of(filename)
        return handle if folder is None else _DecodedFile(handle, folder)

    def get_checkpoint_shard_files(*args, **kwargs):
        # transformers 4 takes the key names of a sharded checkpoint from its index: hide the scales there too.
        files, metadata = original_shards(*args, **kwargs)
        folder = folder_of(files[0]) if files and str(files[0]).endswith(".safetensors") else None
        if folder is not None:
            metadata["all_checkpoint_keys"] = [
                key for key in metadata["all_checkpoint_keys"] if key not in folder.tensors or not folder.is_companion(key)
            ]
        return files, metadata

    def restore():
        modeling_utils.safe_open = original
        modeling_utils.get_checkpoint_shard_files = original_shards

    modeling_utils.safe_open = safe_open
    modeling_utils.get_checkpoint_shard_files = get_checkpoint_shard_files
    return restore


@contextlib.contextmanager
def decode_modelopt_weights():
    """While active, transformers reads the stored weights of ModelOpt safetensors checkpoints as float32.
    Process wide, since transformers opens shards in worker threads; the last of several overlapping loads restores."""
    with _LOCK:
        if not _ACTIVE["loads"]:
            _ACTIVE["restore"] = _install()
        _ACTIVE["loads"] += 1
    try:
        yield
    finally:
        with _LOCK:
            _ACTIVE["loads"] -= 1
            if not _ACTIVE["loads"]:
                _ACTIVE.pop("restore")()
