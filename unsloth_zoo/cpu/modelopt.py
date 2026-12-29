# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Decodes ModelOpt weights under their checkpoint names as transformers reads them, since transformers has no ModelOpt quantizer."""

import contextlib
import glob
import json
import os
import re
import threading

import torch

__all__ = ["modelopt_format", "decode_modelopt_weights", "drop_modelopt_quantization_config"]

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_COMPANIONS = (".weight_scale_2", ".weight_scale_inv", ".weight_scale", ".input_scale", ".output_scale")
_KV_CACHE_SCALE = re.compile(r"\.[qkv]_scale$")
_LOCK = threading.RLock()
_ACTIVE = {"loads": 0, "restore": None}


def _as_dict(quant):
    if hasattr(quant, "to_dict"):
        quant = quant.to_dict()
    return quant if isinstance(quant, dict) else {}


def _is_modelopt(quant):
    """"modelopt_mixed" is how some MIXED_PRECISION exports spell it (Nemotron-3.5-Super-VL); ModelOpt up to 0.33 wrote none."""
    method = quant.get("quant_method")
    return str(method).lower() in ("modelopt", "modelopt_mixed") if method else isinstance(quant.get("quant_algo"), str)


def _algo(quant):
    nested = _as_dict(quant.get("quantization"))
    return str(quant.get("quant_algo") or nested.get("quant_algo") or "quantized")


def modelopt_format(model_name, config = None, **hub_kwargs):
    """quant_algo of a ModelOpt checkpoint, else None; older exports name it only in hf_quant_config.json."""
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
                return _algo(quant) if _is_modelopt(quant) else None
        from transformers.utils import cached_file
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
        if quant is not None and _is_modelopt(_as_dict(quant)):
            del holder.quantization_config


def _decode_fp8(codes, scale):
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
    if tuple(scale.shape) != (*codes.shape[:-1], codes.shape[-1] // 8) or scale_2.numel() != 1:
        return None
    lut = torch.tensor([*_E2M1, *(-v for v in _E2M1)], dtype = torch.float32)
    out = lut[torch.stack((codes & 15, codes >> 4), -1).flatten().int()]
    out = out.view(*scale.shape, 16).mul_((scale.to(torch.float32) * scale_2.to(torch.float32).reshape(())).unsqueeze(-1))
    return out.view(*codes.shape[:-1], codes.shape[-1] * 2)


def _shards_of(file):
    """All files of the checkpoint `file` belongs to; its folder may hold other variants with the same tensor names."""
    from unsloth_zoo.shard_names import _shard_name_stays_inside
    path, name = os.path.split(file)
    for index in sorted(glob.glob(os.path.join(glob.escape(path), "*.safetensors.index*.json"))):
        with open(index, encoding = "utf-8") as f:
            names = set(json.load(f)["weight_map"].values())
        if name in names:
            return [os.path.join(path, n) for n in sorted(filter(_shard_name_stays_inside, names))]
    return [file]


def _has_another_quantizer(path):
    try:
        with open(os.path.join(path, "config.json"), encoding = "utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return False
    quants = [_as_dict(holder.get("quantization_config")) for holder in (config, _as_dict(config.get("text_config")))]
    return any(quant and not _is_modelopt(quant) for quant in quants)


class _Checkpoint:

    def __init__(self, files, opener):
        self.opener, self.files, self.tensors = opener, {}, {}
        for file in files:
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
        if stored == "F8_E4M3" and self.dtype(key + "_scale_inv") == "U8":
            # MXFP8: one power of two per 32 weights, stored as its exponent + 127 (255 is NaN, which no weight uses).
            scale = "U8"
            out = _decode_fp8(self.read(key), torch.exp2(self.read(key + "_scale_inv").float() - 127))
        elif stored == "F8_E4M3" and scale is not None:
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
    def __init__(self, checkpoint, key):
        self.checkpoint, self.key = checkpoint, key

    def get_dtype(self):
        return "F32"

    def get_shape(self):
        return self.checkpoint.shape(self.key)

    def __getitem__(self, index):
        return self.checkpoint.decode(self.key)[index]


class _DecodedFile:

    def __init__(self, handle, checkpoint):
        self._handle, self._checkpoint = handle, checkpoint

    def __getattr__(self, name):
        return getattr(self._handle, name)

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, *args):
        return self._handle.__exit__(*args)

    def keys(self):
        return [key for key in self._handle.keys() if not self._checkpoint.is_companion(key)]

    def offset_keys(self):
        return [key for key in self._handle.offset_keys() if not self._checkpoint.is_companion(key)]

    def get_slice(self, key):
        return _DecodedSlice(self._checkpoint, key) if self._checkpoint.is_stored(key) else self._handle.get_slice(key)

    def get_tensor(self, key):
        return self._checkpoint.decode(key) if self._checkpoint.is_stored(key) else self._handle.get_tensor(key)


def _install():
    from transformers import modeling_utils
    from transformers.quantizers.auto import AutoHfQuantizer

    supports_quant_method = AutoHfQuantizer.supports_quant_method
    original, checkpoints = modeling_utils.safe_open, {}
    original_shards = modeling_utils.get_checkpoint_shard_files

    def checkpoint_of(filename):
        file = os.path.abspath(os.fspath(filename))
        with _LOCK:
            if file not in checkpoints:
                files = _shards_of(file)
                # No ModelOpt marker is required here: it may be only in the caller's own config.
                checkpoint = None if _has_another_quantizer(os.path.dirname(file)) else _Checkpoint(files, original)
                if checkpoint is not None and not any(map(checkpoint.is_stored, checkpoint.tensors)):
                    checkpoint = None
                checkpoints.update(dict.fromkeys(files, checkpoint))
            return checkpoints[file]

    def safe_open(filename, *args, **kwargs):
        handle, checkpoint = original(filename, *args, **kwargs), checkpoint_of(filename)
        return handle if checkpoint is None else _DecodedFile(handle, checkpoint)

    def get_checkpoint_shard_files(*args, **kwargs):
        # transformers 4 takes the key names of a sharded checkpoint from its index: hide the scales there too.
        files, metadata = original_shards(*args, **kwargs)
        checkpoint = checkpoint_of(files[0]) if files and str(files[0]).endswith(".safetensors") else None
        if checkpoint is not None:
            metadata["all_checkpoint_keys"] = [
                key for key in metadata["all_checkpoint_keys"] if key not in checkpoint.tensors or not checkpoint.is_companion(key)
            ]
        return files, metadata

    def skip_unnamed_modelopt(quant):
        # transformers raises on a config without quant_method, but skips one that names ModelOpt.
        if isinstance(quant, dict) and not quant.get("quant_method") and _is_modelopt(quant):
            return False
        return supports_quant_method(quant)

    def restore():
        AutoHfQuantizer.supports_quant_method = staticmethod(supports_quant_method)
        modeling_utils.safe_open = original
        modeling_utils.get_checkpoint_shard_files = original_shards

    AutoHfQuantizer.supports_quant_method = staticmethod(skip_unnamed_modelopt)
    modeling_utils.safe_open = safe_open
    modeling_utils.get_checkpoint_shard_files = get_checkpoint_shard_files
    return restore


@contextlib.contextmanager
def decode_modelopt_weights():
    """Patches transformers process-wide, since it opens shards in worker threads; overlapping loads share one patch."""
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
