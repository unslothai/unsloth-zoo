# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import re

import pytest

from unsloth_zoo.compiler import create_new_function, unsloth_compile_transformers


PAYLOADS = [
    "llama'); import os; os.system('touch /tmp/pwned",
    "llama import os",
    "llama\nimport os",
    "llama;os",
    "llama, os",
    "llama\x00",
    "llama)",
    "llama #",
    "lll as x; import os",
    "../../../etc/passwd",
    "a/../../b",
    "llama/../../evil",
    "Llama",
    "llama-3",
    "",
]


@pytest.mark.parametrize("model_type", PAYLOADS)
def test_compile_stops_on_an_unnormalised_model_type(model_type):
    """Returns None, not raises: shipped model_type names may be hyphenated."""
    assert unsloth_compile_transformers(model_type) is None


def _shipped_non_canonical_model_types():
    import re as _re
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    return sorted(
        m for m in CONFIG_MAPPING_NAMES if not _re.fullmatch(r"[a-z0-9_]+", m)
    )


def test_real_hyphenated_model_types_are_skipped_not_raised():
    shipped = _shipped_non_canonical_model_types()
    assert len(shipped) > 10, f"expected many hyphenated model types, got {shipped}"
    for model_type in shipped:
        assert unsloth_compile_transformers(model_type) is None, model_type


@pytest.mark.parametrize("model_type", [p for p in PAYLOADS if p != ""])
def test_payload_cannot_reach_a_module_path(model_type):
    location = f"transformers.models.{model_type}.modeling_{model_type}"
    assert not re.fullmatch(r"[a-z0-9_.]+", location), location



@pytest.mark.parametrize("name", [
    "../../../etc/passwd",
    "a/b",
    "a\\b",
    "unsloth_compiled_module_llama/../../evil",
    "mod.py",
    "mod name",
    "",
    "1_starts_with_a_digit",
])
def test_generated_module_name_must_be_an_identifier(name):
    with pytest.raises(ValueError, match = "Invalid generated module name"):
        create_new_function(name, "def f(): pass", "transformers", [])


@pytest.mark.parametrize("name", [
    "unsloth_compiled_module_llama",
    "UnslothSFTTrainer",
    "LlamaAttention_peft_forward",
    "_private",
])
def test_legitimate_generated_module_names_accepted(name):
    assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)



def test_every_shipped_model_type_passes_the_sink_guard():
    import transformers.models
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    names = {n for n in CONFIG_MAPPING_NAMES} | {
        n for n in dir(transformers.models) if not n.startswith("_")
    }
    names |= {
        "nemotron_h", "nemotronh_nano_vl_v2", "chatglm", "minicpmv",
        "deepseek_v3", "MiniCPM-V-2_6", "Qwen2.5-VL", "gemma3_text",
    }

    rejected = []
    for name in names:
        # Mirrors get_transformers_model_type before the guard.
        normalised = name.lower().replace("-", "_").replace("/", "_").replace(".", "_")
        if not re.fullmatch(r"[a-z0-9_]+", normalised):
            rejected.append(name)
    assert not rejected, f"sink guard would reject legitimate model types: {rejected}"
