# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib.util
import os
import pathlib
import sys
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
from gguf import GGMLQuantizationType, GGUFWriter  # noqa: E402


def _load_llama_cpp_module():
    repo_root = Path(__file__).resolve().parents[1]
    module_path = repo_root / "unsloth_zoo" / "llama_cpp.py"
    spec = importlib.util.spec_from_file_location("llama_cpp_gguf_verify", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope = "module")
def llama_cpp():
    return _load_llama_cpp_module()


# The three keys `llama_model_base::load_hparams` reads for every architecture.
UNIVERSAL = {
    "llama.context_length": 4096,
    "llama.embedding_length": 64,
    "llama.block_count": 2,
}
INDEXER = {
    "llama.attention.indexer.head_count": 4,
    "llama.attention.indexer.key_length": 32,
    "llama.attention.indexer.top_k": 8,
}


def write_gguf(path, architecture = "llama", keys = None, tensors = None,
               raw_dtype = None):
    """Writes GGUF with given keys; None tensor is 2x2 ones; raw_dtype marks quantized blocks."""
    writer = GGUFWriter(str(path), architecture)
    for key, value in (keys or {}).items():
        if isinstance(value, str):
            writer.add_string(key, value)
        else:
            writer.add_uint32(key, int(value))
    for name, array in (tensors or {}).items():
        if array is None:
            array = np.ones((2, 2), dtype = np.float32)
        if raw_dtype is None:
            writer.add_tensor(name, array)
        else:
            writer.add_tensor(
                name, array, raw_shape = array.shape, raw_dtype = raw_dtype,
            )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


def test_complete_file_has_no_problems(llama_cpp, tmp_path):
    path = write_gguf(tmp_path / "ok.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": None})
    assert llama_cpp.gguf_metadata_problems(path) == []


@pytest.mark.parametrize("missing", sorted(UNIVERSAL))
def test_missing_universal_key_is_reported(llama_cpp, tmp_path, missing):
    keys = {k: v for k, v in UNIVERSAL.items() if k != missing}
    path = write_gguf(tmp_path / "bad.gguf", keys = keys,
                      tensors = {"blk.0.attn_q.weight": None})
    problems = llama_cpp.gguf_metadata_problems(path)
    assert any(missing in problem for problem in problems), problems


def test_missing_architecture_is_reported(llama_cpp, tmp_path):
    path = write_gguf(tmp_path / "noarch.gguf", architecture = "",
                      keys = UNIVERSAL, tensors = {"blk.0.attn_q.weight": None})
    problems = llama_cpp.gguf_metadata_problems(path)
    assert any("general.architecture" in problem for problem in problems), problems


def test_indexer_tensor_without_indexer_metadata_is_reported(llama_cpp, tmp_path):
    path = write_gguf(
        tmp_path / "indexer.gguf", keys = UNIVERSAL,
        tensors = {"blk.0.attn_q.weight": None, "blk.0.indexer.k_proj.weight": None},
    )
    problems = llama_cpp.gguf_metadata_problems(path)
    reported = " ".join(problems)
    for key in INDEXER:
        assert key in reported, problems
    assert "blk.0.indexer.k_proj.weight" in reported, problems


def test_the_minimax_shape_is_still_refused_for_a_requiring_architecture(llama_cpp, tmp_path):
    """minimax-m3.cpp:21-25 reads all three indexer keys with no trailing `false`, so they are required."""
    path = write_gguf(
        tmp_path / "minimax.gguf", architecture = "minimax-m3", keys = {
            "minimax-m3.context_length": 8,
            "minimax-m3.embedding_length": 4,
            "minimax-m3.block_count": 1,
        },
        tensors = {"blk.0.attn_q.weight": None, "blk.0.indexer.k_proj.weight": None},
    )
    reported = " ".join(llama_cpp.gguf_metadata_problems(path))
    assert "minimax-m3.attention.indexer.head_count" in reported


def test_an_architecture_that_reads_the_indexer_keys_optionally_is_exempt(llama_cpp, tmp_path):
    """src/models/hy-v4.cpp:46-48 reads the three indexer keys as optional (trailing `false`)."""
    path = write_gguf(
        tmp_path / "hyv4.gguf", architecture = "hy_v4", keys = {
            "hy_v4.context_length": 8,
            "hy_v4.embedding_length": 4,
            "hy_v4.block_count": 1,
        },
        tensors = {"blk.0.attn_q.weight": None, "blk.0.indexer.k_proj.weight": None},
    )
    assert llama_cpp.gguf_metadata_problems(path) == []


def test_every_conditional_entry_declares_its_exempt_architectures(llama_cpp):
    tables = (
        llama_cpp.GGUF_CONDITIONAL_REQUIRED_KEYS,
        llama_cpp.GGUF_CONDITIONAL_ADVISORY_KEYS,
    )
    for table in tables:
        for entry in table:
            marker, templates, exempt, reason = entry
            assert isinstance(marker, str) and marker
            assert templates and all("{arch}" in t for t in templates)
            assert isinstance(exempt, frozenset)
            assert isinstance(reason, str) and reason


def test_indexer_metadata_present_is_accepted(llama_cpp, tmp_path):
    path = write_gguf(
        tmp_path / "indexer_ok.gguf", keys = {**UNIVERSAL, **INDEXER},
        tensors = {"blk.0.attn_q.weight": None, "blk.0.indexer.k_proj.weight": None},
    )
    assert llama_cpp.gguf_metadata_problems(path) == []


def test_indexer_compressor_tensors_also_imply_the_keys(llama_cpp, tmp_path):
    """llama.cpp also spells tensors `indexer_compressor_kv`, which an `indexer.` prefix test would miss."""
    path = write_gguf(
        tmp_path / "compressor.gguf", keys = UNIVERSAL,
        tensors = {"blk.0.indexer_compressor_kv.weight": None},
    )
    problems = llama_cpp.gguf_metadata_problems(path)
    assert any("indexer.head_count" in problem for problem in problems), problems


def test_ssm_tensor_implies_conv_kernel(llama_cpp, tmp_path):
    path = write_gguf(tmp_path / "ssm.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.ssm_conv1d.weight": None})
    problems = llama_cpp.gguf_metadata_problems(path)
    assert any("llama.ssm.conv_kernel" in problem for problem in problems), problems


def test_expert_tensors_imply_expert_counts_as_a_warning(llama_cpp, tmp_path):
    """A missing `expert_count` is only a warning because a converter can legitimately reach that state."""
    path = write_gguf(tmp_path / "moe.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.ffn_gate_exps.weight": None})
    assert llama_cpp.gguf_metadata_problems(path) == []
    warnings = llama_cpp.gguf_metadata_warnings(path)
    reported = " ".join(warnings)
    assert "llama.expert_count" in reported, warnings
    assert "llama.expert_used_count" in reported, warnings


def test_an_moe_export_missing_expert_count_is_not_refused(llama_cpp, tmp_path, caplog):
    import logging
    path = write_gguf(tmp_path / "moe_ok.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.ffn_gate_exps.weight": None})
    with caplog.at_level(logging.WARNING):
        llama_cpp._verify_converted_gguf([path])
    assert "llama.expert_count" in caplog.text


def test_mmproj_is_exempt(llama_cpp, tmp_path):
    path = write_gguf(tmp_path / "mmproj.gguf", architecture = "clip", keys = {},
                      tensors = {"blk.0.attn_q.weight": None, "mm.0.weight": None})
    assert llama_cpp.gguf_metadata_problems(path) == []


def test_file_without_blocks_is_exempt(llama_cpp, tmp_path):
    path = write_gguf(tmp_path / "vocab.gguf", keys = {},
                      tensors = {"token_embd.weight": None})
    assert llama_cpp.gguf_metadata_problems(path) == []


def test_unreadable_file_is_reported_not_raised(llama_cpp, tmp_path):
    path = tmp_path / "junk.gguf"
    path.write_bytes(b"not a gguf at all")
    problems = llama_cpp.gguf_metadata_problems(str(path))
    assert problems and "could not be read" in problems[0], problems



def test_any_shard_resolves_to_the_whole_set(llama_cpp, tmp_path):
    """Only shard 1 carries the KV metadata."""
    write_gguf(tmp_path / "m-00001-of-00002.gguf", keys = UNIVERSAL,
               tensors = {"blk.0.attn_q.weight": None})
    second = write_gguf(tmp_path / "m-00002-of-00002.gguf", architecture = "llama",
                        keys = {}, tensors = {"blk.1.indexer.k_proj.weight": None})

    siblings = llama_cpp._gguf_shard_siblings(second)
    assert [Path(p).name for p in siblings] == [
        "m-00001-of-00002.gguf", "m-00002-of-00002.gguf",
    ]
    problems = llama_cpp.gguf_metadata_problems(second)
    assert not any("general.architecture" in problem for problem in problems), problems
    assert any("indexer.head_count" in problem for problem in problems), problems


def test_a_lone_file_is_its_own_shard_set(llama_cpp, tmp_path):
    path = write_gguf(tmp_path / "solo.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": None})
    assert llama_cpp._gguf_shard_siblings(path) == [path]


def test_a_missing_middle_shard_is_reported(llama_cpp, tmp_path):
    """The declared shard count lives only in the `-of-NNNNN` filename suffix."""
    first = write_gguf(tmp_path / "m-00001-of-00003.gguf", keys = UNIVERSAL,
                       tensors = {"blk.0.attn_q.weight": None})
    write_gguf(tmp_path / "m-00003-of-00003.gguf", architecture = "llama",
               keys = {}, tensors = {"blk.2.attn_q.weight": None})

    assert llama_cpp._gguf_missing_shards(first) == ["m-00002-of-00003.gguf"]
    problems = llama_cpp.gguf_metadata_problems(first)
    assert any("m-00002-of-00003.gguf" in problem for problem in problems), problems
    assert any("incomplete" in problem for problem in problems), problems
    third = tmp_path / "m-00003-of-00003.gguf"
    assert any(
        "m-00002-of-00003.gguf" in problem
        for problem in llama_cpp.gguf_metadata_problems(str(third))
    )


def test_a_corrupt_later_shard_is_reported_as_a_problem(llama_cpp, tmp_path):
    first = write_gguf(tmp_path / "b-00001-of-00002.gguf", keys = UNIVERSAL,
                       tensors = {"blk.0.attn_q.weight": None})
    corrupt = tmp_path / "b-00002-of-00002.gguf"
    corrupt.write_bytes(b"not a gguf at all")

    problems = llama_cpp.gguf_metadata_problems(first)
    assert any("b-00002-of-00002.gguf" in problem for problem in problems), problems
    assert any("could not be read" in problem for problem in problems), problems

    assert llama_cpp.gguf_metadata_warnings(first) == []


def test_a_complete_shard_set_reports_nothing_missing(llama_cpp, tmp_path):
    first = write_gguf(tmp_path / "c-00001-of-00002.gguf", keys = UNIVERSAL,
                       tensors = {"blk.0.attn_q.weight": None})
    write_gguf(tmp_path / "c-00002-of-00002.gguf", architecture = "llama",
               keys = {}, tensors = {"blk.1.attn_q.weight": None})

    assert llama_cpp._gguf_missing_shards(first) == []
    assert llama_cpp.gguf_metadata_problems(first) == []
    solo = write_gguf(tmp_path / "solo2.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": None})
    assert llama_cpp._gguf_missing_shards(solo) == []


def test_assert_correct_gguf_checks_each_split_set_once(llama_cpp, tmp_path, monkeypatch):
    shards = [
        str(write_gguf(tmp_path / f"m-{index:05d}-of-00004.gguf",
                       keys = UNIVERSAL if index == 1 else {},
                       tensors = {f"blk.{index - 1}.attn_q.weight": None}))
        for index in range(1, 5)
    ]
    seen = []
    monkeypatch.setattr(
        llama_cpp, "_assert_correct_gguf",
        lambda name, *args, **kwargs: seen.append(name),
    )

    llama_cpp.assert_correct_gguf(shards, model = None, tokenizer = None)

    assert seen == [shards[0]], seen

    other = str(write_gguf(tmp_path / "other.gguf", keys = UNIVERSAL,
                           tensors = {"blk.0.attn_q.weight": None}))
    seen.clear()
    llama_cpp.assert_correct_gguf(shards + [other], model = None, tokenizer = None)
    assert seen == [shards[0], other], seen


def test_a_damaged_non_final_tensor_is_caught(llama_cpp, tmp_path):
    path = write_gguf(
        tmp_path / "zeroed.gguf", keys = UNIVERSAL,
        tensors = {
            "blk.0.attn_q.weight": np.ones((8, 8), dtype = np.float32),
            "blk.1.attn_q.weight": np.zeros((8, 8), dtype = np.float32),
            "output_norm.weight":  np.ones((8,), dtype = np.float32),
        },
    )
    problems = llama_cpp.gguf_tensor_problems(path)
    assert any("blk.1.attn_q.weight" in problem and "entirely zero" in problem
               for problem in problems), problems


def test_a_clean_file_has_no_tensor_problems(llama_cpp, tmp_path):
    path = write_gguf(
        tmp_path / "clean.gguf", keys = UNIVERSAL,
        tensors = {f"blk.{i}.attn_q.weight": np.full((8, 8), 0.5, dtype = np.float32)
                   for i in range(6)},
    )
    assert llama_cpp.gguf_tensor_problems(path) == []


def test_non_finite_values_are_caught(llama_cpp, tmp_path):
    bad = np.ones((8, 8), dtype = np.float32)
    bad[0, 0] = np.nan
    path = write_gguf(tmp_path / "nan.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": bad})
    problems = llama_cpp.gguf_tensor_problems(path)
    assert any("NaN or Inf" in problem for problem in problems), problems


def test_a_zero_bias_is_not_a_problem(llama_cpp, tmp_path):
    path = write_gguf(
        tmp_path / "bias.gguf", keys = UNIVERSAL,
        tensors = {
            "blk.0.attn_q.weight": np.ones((8, 8), dtype = np.float32),
            "blk.0.attn_q.bias":   np.zeros((8,), dtype = np.float32),
        },
    )
    assert llama_cpp.gguf_tensor_problems(path) == []


def test_a_zeroed_identity_projection_is_not_a_problem(llama_cpp, tmp_path):
    """LLaMA Pro block expansion (arXiv 2401.02415) leaves o_proj and down_proj exactly zero."""
    path = write_gguf(
        tmp_path / "identity.gguf", keys = UNIVERSAL,
        tensors = {
            "blk.0.attn_q.weight":      np.ones((8, 8), dtype = np.float32),
            "blk.3.attn_output.weight": np.zeros((8, 8), dtype = np.float32),
            "blk.3.ffn_down.weight":    np.zeros((8, 8), dtype = np.float32),
        },
    )
    assert llama_cpp.gguf_tensor_problems(path) == []


def test_an_ordinary_zeroed_block_weight_is_still_refused(llama_cpp, tmp_path):
    path = write_gguf(
        tmp_path / "damaged.gguf", keys = UNIVERSAL,
        tensors = {
            "blk.0.attn_q.weight":   np.ones((8, 8), dtype = np.float32),
            "blk.5.attn_q.weight":   np.zeros((8, 8), dtype = np.float32),
            "blk.5.ffn_up.weight":   np.zeros((8, 8), dtype = np.float32),
        },
    )
    problems = llama_cpp.gguf_tensor_problems(path)
    assert any("blk.5.attn_q.weight" in problem for problem in problems), problems
    assert any("blk.5.ffn_up.weight" in problem for problem in problems), problems


def test_a_zeroed_f16_tensor_is_caught(llama_cpp, tmp_path):
    """gguf-py can return half precision as raw bytes, which an `np.floating` guard skips."""
    path = write_gguf(
        tmp_path / "f16.gguf", keys = UNIVERSAL,
        tensors = {
            "blk.0.attn_q.weight": np.ones((8, 8), dtype = np.float16),
            "blk.1.attn_q.weight": np.zeros((8, 8), dtype = np.float16),
        },
    )
    problems = llama_cpp.gguf_tensor_problems(path)
    assert any("blk.1.attn_q.weight" in problem for problem in problems), problems


def test_an_f16_infinity_is_caught(llama_cpp, tmp_path):
    bad = np.ones((8, 8), dtype = np.float16)
    bad[3, 3] = np.inf
    path = write_gguf(tmp_path / "f16inf.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": bad})
    problems = llama_cpp.gguf_tensor_problems(path)
    assert any("NaN or Inf" in problem for problem in problems), problems



def test_sampling_is_deterministic_and_covers_the_ends(llama_cpp):
    first = llama_cpp._gguf_sample_indices(236, 8, ("model.gguf", 236))
    again = llama_cpp._gguf_sample_indices(236, 8, ("model.gguf", 236))
    assert first == again
    assert first[0] == 0 and first[-1] == 235
    assert len(first) == 10
    other = llama_cpp._gguf_sample_indices(236, 8, ("other.gguf", 236))
    assert other != first


def test_sampling_returns_everything_for_a_small_file(llama_cpp):
    assert llama_cpp._gguf_sample_indices(5, 8, ("x", 5)) == [0, 1, 2, 3, 4]
    assert llama_cpp._gguf_sample_indices(0, 8, ("x", 0)) == []


def test_sample_size_env_is_read_at_the_call(llama_cpp, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_VERIFY_TENSORS", "3")
    assert llama_cpp._gguf_sample_size() == 3
    monkeypatch.setenv("UNSLOTH_GGUF_VERIFY_TENSORS", "not a number")
    assert llama_cpp._gguf_sample_size() == llama_cpp.GGUF_VERIFY_SAMPLE_DEFAULT
    monkeypatch.delenv("UNSLOTH_GGUF_VERIFY_TENSORS")
    assert llama_cpp._gguf_sample_size() == llama_cpp.GGUF_VERIFY_SAMPLE_DEFAULT



def test_the_gate_refuses_a_file_missing_required_metadata(llama_cpp, tmp_path):
    keys = {k: v for k, v in UNIVERSAL.items() if k != "llama.block_count"}
    path = write_gguf(tmp_path / "bad.gguf", keys = keys,
                      tensors = {"blk.0.attn_q.weight": None})
    with pytest.raises(RuntimeError, match = "did not pass post conversion verification"):
        llama_cpp._verify_converted_gguf([path])


def test_the_gate_accepts_a_good_file(llama_cpp, tmp_path):
    path = write_gguf(tmp_path / "ok.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": None})
    llama_cpp._verify_converted_gguf([path])


def test_a_legitimately_zero_tensor_outside_the_blocks_is_allowed(llama_cpp, tmp_path):
    """BERT-family `token_types.weight` is legitimately all zeros."""
    path = write_gguf(
        tmp_path / "bert.gguf", keys = UNIVERSAL, tensors = {
            "blk.0.attn_q.weight": np.ones((8, 8), dtype = np.float32),
            "token_types.weight": np.zeros((2, 8), dtype = np.float32),
            "position_embd.weight": np.zeros((4, 8), dtype = np.float32),
        },
    )
    assert llama_cpp.gguf_tensor_problems(path) == []


def test_a_zero_block_weight_is_still_caught(llama_cpp, tmp_path):
    path = write_gguf(
        tmp_path / "damaged.gguf", keys = UNIVERSAL, tensors = {
            "blk.0.attn_q.weight": np.ones((8, 8), dtype = np.float32),
            "blk.5.attn_q.weight": np.zeros((8, 8), dtype = np.float32),
        },
    )
    reported = " ".join(llama_cpp.gguf_tensor_problems(path))
    assert "blk.5.attn_q.weight" in reported


def test_a_non_finite_value_outside_the_blocks_is_still_caught(llama_cpp, tmp_path):
    bad = np.ones((8, 8), dtype = np.float32)
    bad[0, 0] = np.nan
    path = write_gguf(
        tmp_path / "nan_outside.gguf", keys = UNIVERSAL, tensors = {
            "blk.0.attn_q.weight": np.ones((8, 8), dtype = np.float32),
            "token_embd.weight": bad,
        },
    )
    reported = " ".join(llama_cpp.gguf_tensor_problems(path))
    assert "token_embd.weight" in reported


def test_f16_takes_the_float_dtype_path(llama_cpp, tmp_path):
    """If gguf-py stops returning a float16 dtype, F16 tensors would silently go unchecked."""
    bad = np.ones((8, 8), dtype = np.float16)
    bad[0, 0] = np.nan
    path = write_gguf(tmp_path / "f16.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": bad})
    readers = llama_cpp._gguf_open_shards(path)
    tensor = readers[0][1].tensors[0]
    values, mask = llama_cpp._gguf_float_view(tensor)
    assert values is not None and mask is None, "F16 no longer a numpy float dtype"
    assert "blk.0.attn_q.weight" in " ".join(llama_cpp.gguf_tensor_problems(path))


def test_the_gate_skips_tensor_values_on_a_quantized_export(llama_cpp, tmp_path):
    zeros = np.zeros((32, 32), dtype = np.float32)
    plain = write_gguf(tmp_path / "plain.gguf", keys = UNIVERSAL,
                       tensors = {"blk.0.attn_q.weight": zeros})
    with pytest.raises(RuntimeError, match = "entirely zero"):
        llama_cpp._verify_converted_gguf([plain])
    quant = write_gguf(tmp_path / "quant.gguf", keys = UNIVERSAL,
                       tensors = {"blk.0.attn_q.weight": zeros},
                       raw_dtype = GGMLQuantizationType.Q8_0)
    llama_cpp._verify_converted_gguf([quant])


def test_the_dtype_argument_is_ignored(llama_cpp, tmp_path):
    zeros = np.zeros((32, 32), dtype = np.float32)
    path = write_gguf(tmp_path / "ignored.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": zeros})
    for claimed in (None, "bf16", "q4_k_m", "nonsense"):
        with pytest.raises(RuntimeError, match = "entirely zero"):
            llama_cpp._verify_converted_gguf([path], claimed)


def test_a_quantized_file_is_detected_from_its_own_tensors(llama_cpp, tmp_path):
    ones = np.ones((32, 32), dtype = np.float32)
    plain = write_gguf(tmp_path / "f32.gguf", keys = UNIVERSAL,
                       tensors = {"blk.0.attn_q.weight": ones})
    quant = write_gguf(tmp_path / "q8.gguf", keys = UNIVERSAL,
                       tensors = {"blk.0.attn_q.weight": ones},
                       raw_dtype = GGMLQuantizationType.Q8_0)
    assert llama_cpp._gguf_holds_any_float_tensor(llama_cpp._gguf_open_shards(plain))
    assert not llama_cpp._gguf_holds_any_float_tensor(llama_cpp._gguf_open_shards(quant))


def write_mixed_gguf(path, float_tensors, quantized_tensors, architecture = "llama",
                     keys = None, raw_dtype = GGMLQuantizationType.Q8_0):
    writer = GGUFWriter(str(path), architecture)
    for key, value in (keys or {}).items():
        if isinstance(value, str):
            writer.add_string(key, value)
        else:
            writer.add_uint32(key, int(value))
    for name, array in float_tensors.items():
        writer.add_tensor(name, array)
    for name, array in quantized_tensors.items():
        writer.add_tensor(name, array, raw_shape = array.shape, raw_dtype = raw_dtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


def test_a_nan_projector_beside_quantized_blocks_is_still_caught(llama_cpp, tmp_path):
    nan = np.full((32, 32), np.nan, dtype = np.float32)
    ones = np.ones((32, 32), dtype = np.float32)
    path = write_mixed_gguf(
        tmp_path / "mixed.gguf", keys = UNIVERSAL,
        float_tensors = {"mm.0.weight": nan},
        quantized_tensors = {"blk.0.attn_q.weight": ones},
    )
    with pytest.raises(RuntimeError, match = "NaN or Inf"):
        llama_cpp._verify_converted_gguf([path], "q4_k_m")


def test_a_nan_float_block_weight_beside_quantized_blocks_is_caught(llama_cpp, tmp_path):
    nan = np.full((32, 32), np.nan, dtype = np.float32)
    ones = np.ones((32, 32), dtype = np.float32)
    path = write_mixed_gguf(
        tmp_path / "mixed_blk.gguf", keys = UNIVERSAL,
        float_tensors = {"blk.0.attn_norm.weight": nan},
        quantized_tensors = {"blk.0.attn_q.weight": ones},
    )
    with pytest.raises(RuntimeError, match = "NaN or Inf"):
        llama_cpp._verify_converted_gguf([path], "q4_k_m")


def test_a_mixed_file_is_not_counted_as_value_skipped(llama_cpp, tmp_path, caplog):
    ones = np.ones((32, 32), dtype = np.float32)
    path = write_mixed_gguf(
        tmp_path / "clean_mixed.gguf", keys = UNIVERSAL,
        float_tensors = {"mm.0.weight": ones},
        quantized_tensors = {"blk.0.attn_q.weight": ones},
    )
    with caplog.at_level("INFO"):
        llama_cpp._verify_converted_gguf([path], "q4_k_m", print_output = True)
    assert "metadata only" not in caplog.text.lower()


def test_quantized_block_bytes_are_left_alone_in_a_mixed_file(llama_cpp, tmp_path):
    zeros = np.zeros((32, 32), dtype = np.float32)
    ones = np.ones((32, 32), dtype = np.float32)
    path = write_mixed_gguf(
        tmp_path / "zero_block.gguf", keys = UNIVERSAL,
        float_tensors = {"mm.0.weight": ones},
        quantized_tensors = {"blk.0.attn_q.weight": zeros},
    )
    llama_cpp._verify_converted_gguf([path], "q4_k_m")


def test_a_fully_quantized_file_still_gets_the_metadata_gate_only(llama_cpp, tmp_path):
    zeros = np.zeros((32, 32), dtype = np.float32)
    path = write_gguf(tmp_path / "allquant.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": zeros},
                      raw_dtype = GGMLQuantizationType.Q8_0)
    llama_cpp._verify_converted_gguf([path], "q8_0")


def test_verify_gguf_still_checks_quantized_tensors_by_default(llama_cpp, tmp_path):
    zeros = np.zeros((32, 32), dtype = np.float32)
    path = write_gguf(tmp_path / "user.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": zeros},
                      raw_dtype = GGMLQuantizationType.Q8_0)
    assert any("entirely zero" in p for p in llama_cpp.gguf_tensor_problems(path))
    assert llama_cpp.gguf_tensor_problems(path, float_tensors_only = True) == []


def test_the_gate_can_be_turned_off(llama_cpp, tmp_path, monkeypatch):
    keys = {k: v for k, v in UNIVERSAL.items() if k != "llama.block_count"}
    path = write_gguf(tmp_path / "bad.gguf", keys = keys,
                      tensors = {"blk.0.attn_q.weight": None})
    monkeypatch.setenv("UNSLOTH_GGUF_VERIFY", "0")
    llama_cpp._verify_converted_gguf([path])


def test_the_gate_checks_a_split_set_once(llama_cpp, tmp_path):
    first = write_gguf(tmp_path / "m-00001-of-00002.gguf", keys = UNIVERSAL,
                       tensors = {"blk.0.attn_q.weight": None})
    second = write_gguf(tmp_path / "m-00002-of-00002.gguf", keys = {},
                        tensors = {"blk.1.attn_q.weight": None})
    opened = []
    original = llama_cpp._open_gguf_reader
    def counting(path):
        opened.append(path)
        return original(path)
    llama_cpp._open_gguf_reader = counting
    try:
        llama_cpp._verify_converted_gguf([first, second])
    finally:
        llama_cpp._open_gguf_reader = original
    assert len(opened) == 2, opened



def test_the_reader_is_no_longer_rebuilt_with_exec(llama_cpp):
    """Parsed with ast because docstrings in the module still name exec."""
    import ast
    source = Path(llama_cpp.__file__).read_text()
    tree = ast.parse(source)
    verifiers = {
        "gguf_metadata_problems", "gguf_tensor_problems", "_verify_converted_gguf",
        "_assert_correct_gguf", "assert_correct_gguf", "_open_gguf_reader",
        "_gguf_open_shards", "_gguf_degenerate_problem", "_gguf_float_view",
        "_gguf_tokenizer_problems", "_gguf_shape_problems", "_gguf_sample_indices",
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in verifiers:
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                assert inner.func.id not in ("exec", "eval", "compile"), \
                    f"{node.name} still calls {inner.func.id}"


def test_the_public_surface_is_exported(llama_cpp):
    for name in ("assert_correct_gguf", "gguf_metadata_problems", "gguf_tensor_problems"):
        assert name in llama_cpp.__all__, name
        assert callable(getattr(llama_cpp, name)), name


def test_an_unreadable_output_warns_rather_than_refusing(llama_cpp, tmp_path, caplog):
    import logging
    path = tmp_path / "stub.gguf"
    path.write_bytes(b"not a gguf")
    with caplog.at_level(logging.WARNING):
        llama_cpp._verify_converted_gguf([str(path)])
    assert any("was not verified" in record.message for record in caplog.records), caplog.text


def test_an_unreadable_output_is_refused_when_its_own_writer_cannot_reopen_it(
    llama_cpp, tmp_path, monkeypatch
):
    """Only version skew makes unreadable output a warning; the writer's own gguf must reopen it."""
    import contextlib
    path = tmp_path / "stub.gguf"
    path.write_bytes(b"not a gguf")

    @contextlib.contextmanager
    def _pinned(directory):
        yield

    monkeypatch.setattr(llama_cpp, "use_local_gguf", _pinned)
    with pytest.raises(RuntimeError, match = "cannot read it back"):
        llama_cpp._verify_converted_gguf([str(path)], gguf_py_dir = str(tmp_path))


def test_a_writer_tree_that_cannot_be_imported_warns_rather_than_refusing(
    llama_cpp, tmp_path, monkeypatch, caplog
):
    """An ImportError never reached the file's bytes."""
    import contextlib, logging
    path = tmp_path / "fine.gguf"
    write_gguf(path, keys = UNIVERSAL, tensors = {"blk.0.attn_q.weight": None})

    @contextlib.contextmanager
    def _pinned(directory):
        yield

    def _import_fails(_path):
        raise ImportError("No module named 'sentencepiece'")

    monkeypatch.setattr(llama_cpp, "use_local_gguf", _pinned)
    monkeypatch.setattr(llama_cpp, "_open_gguf_reader", _import_fails)
    with caplog.at_level(logging.WARNING):
        llama_cpp._verify_converted_gguf([str(path)], gguf_py_dir = str(tmp_path))
    assert any("was not verified" in record.message for record in caplog.records), caplog.text
    assert any("sentencepiece" in record.message for record in caplog.records), caplog.text


def test_a_quantized_export_does_not_claim_its_values_were_checked(
    llama_cpp, tmp_path, capsys
):
    path = write_gguf(
        tmp_path / "quant.gguf", keys = UNIVERSAL,
        tensors = {"blk.0.attn_q.weight": np.zeros((32, 32), dtype = np.float32)},
        raw_dtype = GGMLQuantizationType.Q8_0,
    )
    llama_cpp._verify_converted_gguf([str(path)], print_output = True)
    out = capsys.readouterr().out
    assert "Verified 1 GGUF file(s)" in out, out
    assert "metadata only" in out, out


def test_the_refusal_names_the_file_and_the_way_out(llama_cpp, tmp_path, monkeypatch):
    import contextlib
    path = tmp_path / "broken-model.gguf"
    path.write_bytes(b"not a gguf")

    @contextlib.contextmanager
    def _pinned(directory):
        yield

    monkeypatch.setattr(llama_cpp, "use_local_gguf", _pinned)
    with pytest.raises(RuntimeError) as raised:
        llama_cpp._verify_converted_gguf([str(path)], gguf_py_dir = str(tmp_path))
    message = str(raised.value)
    assert "broken-model.gguf" in message, message
    assert "UNSLOTH_GGUF_VERIFY=0" in message, message


def test_a_split_set_missing_its_first_shard_says_so(llama_cpp, tmp_path):
    second = write_gguf(tmp_path / "m-00002-of-00002.gguf", keys = {},
                        tensors = {"blk.1.attn_q.weight": None})
    problems = llama_cpp.gguf_metadata_problems(second)
    assert len(problems) == 1, problems
    assert "m-00001-of-00002.gguf" in problems[0], problems
    assert "not present" in problems[0], problems


def test_the_read_back_announces_itself_and_reports_its_cost(llama_cpp, tmp_path, capsys, monkeypatch):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"not a gguf")
    monkeypatch.setattr(llama_cpp, "_gguf_open_shards", lambda f: [(str(path), None)])

    llama_cpp._verify_converted_gguf([str(path)], "bf16", print_output = True)

    out = capsys.readouterr().out
    assert "Reading the GGUF back" in out
    assert "UNSLOTH_GGUF_VERIFY=0" in out, "the opt-out must be named where the cost is paid"
    assert "does not grow with the model" in out
    assert "Verified" not in out, out
    assert "No GGUF file could be read back, so none was verified." in out


def test_a_file_that_was_really_checked_is_the_one_counted(llama_cpp, tmp_path, capsys):
    path = write_gguf(tmp_path / "ok.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": None})
    llama_cpp._verify_converted_gguf([path], "bf16", print_output = True)
    out = capsys.readouterr().out
    assert "Verified 1 GGUF file(s) in " in out and "s." in out, out


def test_an_unreadable_shard_is_not_counted_alongside_a_readable_file(
    llama_cpp, tmp_path, capsys, monkeypatch
):
    good = write_gguf(tmp_path / "good.gguf", keys = UNIVERSAL,
                      tensors = {"blk.0.attn_q.weight": None})
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"not a gguf")

    real_open = llama_cpp._gguf_open_shards

    def _open(target):
        if os.path.basename(str(target)) == "bad.gguf":
            return [(str(target), None)]
        return real_open(target)

    monkeypatch.setattr(llama_cpp, "_gguf_open_shards", _open)
    llama_cpp._verify_converted_gguf([good, str(bad)], "bf16", print_output = True)
    out = capsys.readouterr().out
    assert "Verified 1 GGUF file(s) in " in out, out
    assert "Verified 2" not in out, out


def test_the_announcement_is_not_printed_when_verification_is_off(llama_cpp, tmp_path, capsys,
                                                                 monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_VERIFY", "0")
    path = tmp_path / "m.gguf"
    path.write_bytes(b"not a gguf")
    llama_cpp._verify_converted_gguf([str(path)], "bf16", print_output = True)
    assert "Reading the GGUF back" not in capsys.readouterr().out


def test_the_announcement_is_printed_once_for_a_split_set(llama_cpp, tmp_path, capsys, monkeypatch):
    paths = []
    for i in (1, 2, 3):
        p = tmp_path / f"m-{i:05d}-of-00003.gguf"
        p.write_bytes(b"not a gguf")
        paths.append(str(p))
    monkeypatch.setattr(llama_cpp, "_gguf_open_shards", lambda f: [(paths[0], None)])
    llama_cpp._verify_converted_gguf(paths, "bf16", print_output = True)
    assert capsys.readouterr().out.count("Reading the GGUF back") == 1


class _FakeParameter:
    def __init__(self, shape):
        self.shape = shape


class _FakeModel:

    def __init__(self, shapes):
        self._shapes = shapes

    def named_parameters(self):
        return [(name, _FakeParameter(shape)) for name, shape in self._shapes.items()]


def _two_shard_readers(llama_cpp, tmp_path, second_shape):
    """A second set needs its own directory, as Windows refuses to rewrite mapped files."""
    tmp_path = pathlib.Path(tmp_path)
    tmp_path.mkdir(parents = True, exist_ok = True)
    shapes = {
        "model.layers.0.self_attn.q_proj.weight": (4, 4),
        "model.layers.1.self_attn.q_proj.weight": (4, 4),
    }
    first = write_gguf(
        tmp_path / "model-00001-of-00002.gguf", keys = UNIVERSAL,
        tensors = {"blk.0.attn_q.weight": np.ones((4, 4), dtype = np.float32)},
    )
    second = write_gguf(
        tmp_path / "model-00002-of-00002.gguf", keys = UNIVERSAL,
        tensors = {"blk.1.attn_q.weight": np.ones(second_shape, dtype = np.float32)},
    )
    readers = [
        (first, llama_cpp._open_gguf_reader(first)),
        (second, llama_cpp._open_gguf_reader(second)),
    ]
    return _FakeModel(shapes), readers


def test_a_wrong_shape_past_the_first_shard_is_reported(llama_cpp, tmp_path):
    model, readers = _two_shard_readers(llama_cpp, tmp_path, (2, 2))
    problems = llama_cpp._gguf_shape_problems(model, readers, sample_size = 8)
    assert any("blk.1.attn_q.weight" in problem for problem in problems), problems
    assert any("(2, 2)" in problem for problem in problems), problems


def test_a_correct_split_export_reports_nothing(llama_cpp, tmp_path):
    model, readers = _two_shard_readers(llama_cpp, tmp_path, (4, 4))
    assert llama_cpp._gguf_shape_problems(model, readers, sample_size = 8) == []


@pytest.mark.parametrize("wrong", [False, True])
def test_a_file_from_a_current_llama_quantize_has_the_models_shapes(llama_cpp, tmp_path, wrong):
    """Since December 2026 llama-quantize stores 4 dimensions for every tensor."""
    path = write_gguf(
        tmp_path / "model.Q4_K_M.gguf", keys = UNIVERSAL,
        tensors = {
            "blk.0.attn_q.weight": np.ones((1, 1, 8, 4) if wrong else (1, 1, 4, 8), dtype = np.float32),
            "blk.0.attn_norm.weight": np.ones((1, 1, 1, 8), dtype = np.float32),
        },
    )
    model = _FakeModel({
        "model.layers.0.self_attn.q_proj.weight": (4, 8),
        "model.layers.0.input_layernorm.weight": (8,),
    })
    readers = [(path, llama_cpp._open_gguf_reader(path))]
    problems = llama_cpp._gguf_shape_problems(model, readers, sample_size = 8)
    assert [problem.split("`")[1] for problem in problems] == ["blk.0.attn_q.weight"] * wrong


@pytest.mark.parametrize("stored, model_shape, other, accepted", [
    ((1, 1, 4, 8), (4, 8), (8,), False),
    ((8,), (1, 8), (8,), False),
    ((1, 8), (1, 8), (8,), True),
    ((1, 3, 4, 4), (1, 3, 4, 4), (1, 1, 1, 8), True),
    ((1, 3, 4, 4), (1, 3, 4, 4), (8,), True),
    ((1, 1, 4, 4), (1, 3, 4, 4), (1, 1, 1, 8), False),
    ((1, 3, 4, 4), (3, 1, 4, 4), (1, 1, 1, 8), False),
])
def test_only_a_fully_padded_file_gets_padded_shapes(llama_cpp, tmp_path, stored, model_shape, other, accepted):
    path = write_gguf(
        tmp_path / "model.gguf", keys = UNIVERSAL,
        tensors = {
            "blk.0.attn_q.weight": np.ones(stored, dtype = np.float32),
            "blk.0.attn_norm.weight": np.ones(other, dtype = np.float32),
        },
    )
    model = _FakeModel({
        "model.layers.0.self_attn.q_proj.weight": model_shape,
        "model.layers.0.input_layernorm.weight": (8,),
    })
    problems = llama_cpp._gguf_shape_problems(model, [(path, llama_cpp._open_gguf_reader(path))], sample_size = 8)
    assert (problems == []) == accepted


def test_an_unreadable_later_shard_does_not_break_the_shape_pass(llama_cpp, tmp_path):
    model, readers = _two_shard_readers(llama_cpp, tmp_path, (2, 2))
    readers = [readers[0], (readers[1][0], None)]
    assert llama_cpp._gguf_shape_problems(model, readers, sample_size = 8) == []

    # The second set needs its own directory because the first is still mapped.
    model, readers = _two_shard_readers(llama_cpp, tmp_path / "second", (2, 2))
    assert llama_cpp._gguf_shape_problems(
        model, [(readers[0][0], None)], sample_size = 8,
    ) == []


def _fake_gguf_tree(tmp_path, name = "gguf-py"):
    package = tmp_path / name / "gguf"
    package.mkdir(parents = True)
    (package / "__init__.py").write_text("", encoding = "utf-8")
    return str(tmp_path / name), str(package / "__init__.py")


def test_the_tree_is_derived_from_the_probe_report(llama_cpp, tmp_path):
    tree, location = _fake_gguf_tree(tmp_path)
    assert llama_cpp._gguf_tree_of_location(location) == tree


@pytest.mark.parametrize("location", [None, "", 5, "/nowhere/gguf/__init__.py"])
def test_a_location_that_is_not_a_package_is_refused(llama_cpp, location):
    assert llama_cpp._gguf_tree_of_location(location) is None


def test_a_location_outside_a_gguf_package_is_refused(llama_cpp, tmp_path):
    _tree, location = _fake_gguf_tree(tmp_path, name = "tree")
    moved = Path(location).parent.parent / "notgguf"
    moved.mkdir()
    (moved / "__init__.py").write_text("", encoding = "utf-8")
    assert llama_cpp._gguf_tree_of_location(str(moved / "__init__.py")) is None


def test_the_readback_always_uses_the_tree_that_wrote_the_file(llama_cpp, tmp_path):
    """No version comparison: version ordering cannot establish gguf compatibility."""
    tree, location = _fake_gguf_tree(tmp_path)
    import sys as _sys
    import types as _types
    for parent_version in ("0.9.0", "0.17.1", "0.99.0", None):
        _sys.modules["gguf"] = _types.SimpleNamespace(__version__ = parent_version)
        try:
            assert llama_cpp._gguf_readback_tree(
                {"location": location, "version": "0.17.1"},
            ) == tree, parent_version
        finally:
            _sys.modules.pop("gguf", None)

    _sys.modules["gguf"] = _types.SimpleNamespace(__version__ = "0.17.1")
    try:
        assert llama_cpp._gguf_readback_tree({"location": location}) == tree
    finally:
        _sys.modules.pop("gguf", None)


def test_a_report_with_no_usable_location_still_changes_nothing(llama_cpp, tmp_path):
    assert llama_cpp._gguf_readback_tree(None) is None
    assert llama_cpp._gguf_readback_tree({}) is None
    assert llama_cpp._gguf_readback_tree({"location": "/nowhere/gguf/__init__.py"}) is None


def test_the_conversion_passes_the_derived_tree_to_the_verifier(llama_cpp):
    """Checked through the AST so a call-site refactor does not fail the test."""
    import ast as _ast
    tree = _ast.parse(Path(llama_cpp.__file__).read_text())
    fn = next(n for n in _ast.walk(tree)
              if isinstance(n, _ast.FunctionDef) and n.name == "convert_to_gguf")

    derived = set()
    for node in _ast.walk(fn):
        if isinstance(node, _ast.Assign) and any(
            isinstance(c, _ast.Name) and c.id == "_gguf_readback_tree"
            for c in _ast.walk(node.value)
        ):
            derived.update(t.id for t in node.targets if isinstance(t, _ast.Name))
    assert derived, "convert_to_gguf never derives a read-back tree"

    calls = [n for n in _ast.walk(fn) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name)
             and n.func.id in ("_verify_converted_gguf", "_verify_run_outputs")]
    assert calls, "convert_to_gguf no longer verifies what it wrote"
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords}
        assert "gguf_py_dir" in kw, "a verification call lost gguf_py_dir"
        value = kw["gguf_py_dir"]
        names = {c.id for c in _ast.walk(value) if isinstance(c, _ast.Name)}
        assert names & (derived | {"_gguf_readback_tree"}), (
            "gguf_py_dir is not the derived read-back tree"
        )



class _BareTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = None
    unk_token_id = None


def test_a_projector_gguf_is_not_rejected_for_having_no_vocabulary(llama_cpp, tmp_path):
    path = write_gguf(
        tmp_path / "model.F16-mmproj.gguf", architecture = "clip",
        tensors = {"v.blk.0.attn_q.weight": None},
    )
    llama_cpp.assert_correct_gguf(path, _FakeModel({}), _BareTokenizer(), sample_size = 4)


def test_the_text_model_still_has_its_vocabulary_checked(llama_cpp, tmp_path):
    path = write_gguf(
        tmp_path / "text.gguf", architecture = "llama", keys = UNIVERSAL,
        tensors = {"blk.0.attn_q.weight": None},
    )
    with pytest.raises(RuntimeError) as raised:
        llama_cpp.assert_correct_gguf(path, _FakeModel({}), _BareTokenizer(), sample_size = 4)
    assert "tokenizer" in str(raised.value).lower(), raised.value


def test_the_exemption_is_read_from_the_metadata_pass_constant(llama_cpp):
    source = Path(llama_cpp.__file__).read_text()
    body = source[source.index("def _assert_correct_gguf("):source.index("def assert_correct_gguf(")]
    assert "GGUF_METADATA_EXEMPT_ARCHITECTURES" in body
    assert '"clip"' not in body, "the architecture name is re-spelled instead of imported"


def test_the_named_tree_takes_precedence_over_every_other_path_entry(llama_cpp, tmp_path):
    """sys.path[0] may hold an ambient gguf-py checkout, which the named tree must beat."""
    tree, _location = _fake_gguf_tree(tmp_path)
    decoy = tmp_path / "decoy"
    (decoy / "gguf").mkdir(parents = True)
    (decoy / "gguf" / "__init__.py").write_text("", encoding = "utf-8")

    import sys as _sys

    original = list(_sys.path)
    _sys.path.insert(0, str(decoy))
    try:
        with llama_cpp.use_local_gguf(tree):
            assert _sys.path[0] == tree, _sys.path[:3]
    finally:
        _sys.path[:] = original


def test_two_threads_cannot_swap_gguf_trees_at_once(llama_cpp, tmp_path):
    """sys.path and sys.modules are process-global, so the gguf tree swap must be serialised."""
    import threading

    first, _location = _fake_gguf_tree(tmp_path / "one")
    second, _location = _fake_gguf_tree(tmp_path / "two")

    inside = threading.Event()
    release = threading.Event()
    seen = []

    def hold():
        with llama_cpp.use_local_gguf(first):
            inside.set()
            release.wait(timeout = 10)
            seen.append(("holder", sys.path[0]))

    def overlap():
        inside.wait(timeout = 10)
        with llama_cpp.use_local_gguf(second):
            seen.append(("waiter", sys.path[0]))

    holder = threading.Thread(target = hold)
    waiter = threading.Thread(target = overlap)
    holder.start()
    waiter.start()
    assert inside.wait(timeout = 10), "the first swap never started"
    waiter.join(timeout = 0.5)
    assert waiter.is_alive(), "the second swap entered while the first still held the tree"
    release.set()
    holder.join(timeout = 10)
    waiter.join(timeout = 10)
    assert not holder.is_alive() and not waiter.is_alive()

    assert seen == [("holder", first), ("waiter", second)], seen


class _RecordingNameMap:

    calls: list = []

    def __init__(self, arch, n_blocks):
        type(self).calls.append(n_blocks)
        self.mapping = {}


def _many_parameter_model(llama_cpp, tmp_path, block_count_key = True):
    shapes = {
        "model.layers.0.self_attn.q_proj.weight": (4, 4),
        "model.layers.1.self_attn.q_proj.weight": (4, 4),
    }
    for block in (0, 1):
        for expert in range(2000):
            shapes[f"model.layers.{block}.mlp.experts.{expert}.down_proj.weight"] = (4, 4)
    keys = dict(UNIVERSAL)
    if not block_count_key:
        keys.pop("llama.block_count")
    path = write_gguf(
        tmp_path / "model.gguf", keys = keys,
        tensors = {"blk.0.attn_q.weight": np.ones((4, 4), dtype = np.float32)},
    )
    return _FakeModel(shapes), [(path, llama_cpp._open_gguf_reader(path))]


@pytest.mark.parametrize("block_count_key", [True, False])
def test_the_name_map_is_sized_by_the_blocks_not_the_parameters(
    llama_cpp, tmp_path, monkeypatch, block_count_key,
):
    """TensorNameMap must be sized by block count; a parameter count names absent layers."""
    import gguf.tensor_mapping as tensor_mapping

    _RecordingNameMap.calls = []
    monkeypatch.setattr(tensor_mapping, "TensorNameMap", _RecordingNameMap)
    model, readers = _many_parameter_model(llama_cpp, tmp_path, block_count_key)
    assert llama_cpp._gguf_shape_problems(model, readers, sample_size = 8) == []
    assert _RecordingNameMap.calls == [2], _RecordingNameMap.calls


def test_a_corrupt_shard_is_reported_for_a_projector_too(llama_cpp, tmp_path):
    first = write_gguf(tmp_path / "p-00001-of-00002.gguf", architecture = "clip", keys = {},
                       tensors = {"blk.0.attn_q.weight": None, "mm.0.weight": None})
    (tmp_path / "p-00002-of-00002.gguf").write_bytes(b"not a gguf at all")

    problems = llama_cpp.gguf_metadata_problems(first)
    assert any("p-00002-of-00002.gguf" in problem for problem in problems), problems
    assert any("could not be read" in problem for problem in problems), problems

    ok_first = write_gguf(tmp_path / "q-00001-of-00002.gguf", architecture = "clip", keys = {},
                          tensors = {"blk.0.attn_q.weight": None, "mm.0.weight": None})
    write_gguf(tmp_path / "q-00002-of-00002.gguf", architecture = "clip", keys = {},
               tensors = {"mm.1.weight": None})
    assert llama_cpp.gguf_metadata_problems(ok_first) == []


def test_a_required_run_that_fails_verification_raises(llama_cpp, tmp_path):
    keys = {k: v for k, v in UNIVERSAL.items() if k != "llama.block_count"}
    path = write_gguf(tmp_path / "text.gguf", keys = keys,
                      tensors = {"blk.0.attn_q.weight": None})
    with pytest.raises(RuntimeError, match = "did not pass post conversion verification"):
        llama_cpp._verify_run_outputs(
            [path], "text model", True, "bf16", print_output = False,
        )
    assert os.path.exists(path), "a required run's output is left for the caller to inspect"


def test_a_failed_optional_run_is_dropped_and_the_export_continues(llama_cpp, tmp_path, capsys):
    keys = {k: v for k, v in UNIVERSAL.items() if k != "llama.block_count"}
    path = write_gguf(tmp_path / "mmproj.gguf", keys = keys,
                      tensors = {"blk.0.attn_q.weight": None})
    kept = llama_cpp._verify_run_outputs(
        [path], "vision projector", False, "bf16", print_output = False,
    )
    assert kept is False
    assert not os.path.exists(path), "the bad projector must be removed so nothing uploads it"
    out = capsys.readouterr().out
    assert "vision projector" in out
    assert "text model was converted" in out


def test_a_clean_optional_run_is_kept(llama_cpp, tmp_path):
    path = write_gguf(tmp_path / "mmproj.gguf", architecture = "clip",
                      keys = {}, tensors = {"mm.0.weight": None})
    assert llama_cpp._verify_run_outputs(
        [path], "vision projector", False, "bf16", print_output = False,
    ) is True
    assert os.path.exists(path)


def test_the_conversion_drops_only_the_failed_optional_runs_files(llama_cpp):
    import ast as _ast
    tree = _ast.parse(Path(llama_cpp.__file__).read_text())
    fn = next(n for n in _ast.walk(tree)
              if isinstance(n, _ast.FunctionDef) and n.name == "convert_to_gguf")
    calls = [n for n in _ast.walk(fn) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "_verify_run_outputs"]
    assert calls, "convert_to_gguf no longer verifies per run"
    for call in calls:
        args = [a for a in call.args if isinstance(a, _ast.Name)]
        assert any(a.id.endswith("required") for a in args), \
            "the run's required flag is not reaching the verifier"
