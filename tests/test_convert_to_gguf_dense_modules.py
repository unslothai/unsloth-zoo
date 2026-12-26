# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import json
import textwrap

import pytest

from unsloth_zoo import llama_cpp

FLAG = "--sentence-transformers-dense-modules"
OLD_NAME, NEW_NAME = "sentence_transformers.models.Dense", "sentence_transformers.base.modules.dense.Dense"
IDENTITY = "torch.nn.modules.linear.Identity"
GEMMA = (("2_Dense", 32, 96), ("3_Dense", 96, 32))


def _export(tmp_path, capsys, layers = GEMMA, architecture = "Gemma3TextModel", declares = True, knows_new_name = True,
            dense_type = OLD_NAME, weights = "model.safetensors", **overrides):
    """Run convert_to_gguf on a sentence-transformers folder: (was the flag passed, was the user warned)."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": [architecture], "hidden_size": 32}), encoding = "utf-8")
    modules = [
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
    ]
    for path, wide_in, wide_out in layers:
        modules.append({"idx": len(modules), "name": path, "path": path, "type": dense_type})
        (model / path).mkdir()
        (model / path / weights).touch()
        (model / path / "config.json").write_text(json.dumps({
            "in_features": wide_in, "out_features": wide_out, "bias": False, "activation_function": IDENTITY, **overrides,
        }), encoding = "utf-8")
    (model / "modules.json").write_text(json.dumps(modules), encoding = "utf-8")

    converter = tmp_path / "converter.py"
    converter.write_text(textwrap.dedent(f"""
        import argparse
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--outfile")
        parser.add_argument("--outtype")
        parser.add_argument("--split-max-size")
        {f'parser.add_argument("{FLAG}", action="store_true")' if declares else ''}
        parser.add_argument("model_dir")
        args = parser.parse_args()
        {'' if knows_new_name else f'args.model_dir == "{OLD_NAME}"'}
        Path(args.outfile).write_bytes(b"GGUF")
        Path(args.outfile + ".flag").write_text(str(getattr(args, "sentence_transformers_dense_modules", False)))
    """), encoding = "utf-8")
    output = tmp_path / "output.gguf"
    llama_cpp.convert_to_gguf(
        model_name = str(output), input_folder = str(model), converter_location = str(converter), quantization_type = "f16",
    )
    flagged = (tmp_path / "output.gguf.flag").read_text() == "True"
    return flagged, "will not hold this model's Dense layers" in capsys.readouterr().out


@pytest.mark.parametrize("case", (
    dict(),
    dict(dense_type = NEW_NAME),
    dict(knows_new_name = False),
), ids = ("saved_before_5_4", "saved_since_5_4", "converter_of_2025"))
def test_embedding_gemma_keeps_its_dense_layers(tmp_path, capsys, case):
    assert _export(tmp_path, capsys, **case) == (True, False)


@pytest.mark.parametrize("case", (
    dict(bias = True),
    dict(use_residual = True),
    dict(activation_function = "torch.nn.modules.activation.Tanh"),
    dict(layers = (("2_Dense", 32, 96), ("3_Dense", 96, 16))),
    dict(layers = (("2_Dense", 32, 32),)),
    dict(layers = GEMMA + (("4_Dense", 32, 32),)),
    dict(weights = "pytorch_model.bin"),
    dict(declares = False),
    dict(knows_new_name = False, dense_type = NEW_NAME),
    dict(architecture = "BertModel"),
    dict(layers = (("1_Dense", 32, 16),), architecture = "ModernBertModel", dense_type = "pylate.models.Dense.Dense"),
), ids = ("bias", "residual", "activation", "narrower", "one_layer", "three_layers", "pickle", "older_converter",
          "converter_of_2025", "other_encoder", "pylate"))
def test_dense_layers_that_cannot_be_kept_are_named(tmp_path, capsys, case):
    assert _export(tmp_path, capsys, **case) == (False, True)


@pytest.mark.parametrize("case", (
    dict(layers = ()),
    # llama.cpp reads LFM2-ColBERT's projection without being asked, whichever library saved it.
    dict(layers = (("1_Dense", 32, 16),), architecture = "Lfm2Model", dense_type = "pylate.models.Dense.Dense"),
    dict(layers = (("1_Dense", 32, 16),), architecture = "Lfm2BidirectionalModel", dense_type = NEW_NAME),
), ids = ("no_dense", "lfm2_pylate", "lfm2_sentence_transformers"))
def test_other_exports_stay_as_they_were(tmp_path, capsys, case):
    assert _export(tmp_path, capsys, **case) == (False, False)
