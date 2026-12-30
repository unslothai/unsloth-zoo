# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os, types, pytest, torch
from unittest import mock
from transformers import AutoModelForCausalLM

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _loader():
    import unsloth_zoo.cpu.loader as L
    return L


def _model(L):
    m = AutoModelForCausalLM.from_pretrained(TINY, torch_dtype = torch.float32)
    m.push_to_hub_merged = types.MethodType(L.push_to_hub_merged, m)
    m.save_pretrained_merged = types.MethodType(L.save_pretrained_merged, m)
    return m


def _fake_api(private_flag):
    api = mock.MagicMock()
    api.create_repo.return_value = types.SimpleNamespace(repo_id = "me/existing")
    api.repo_info.return_value = types.SimpleNamespace(private = private_flag)
    return api


def test_private_push_to_existing_public_repo_refused():
    L = _loader()
    m = _model(L)
    with mock.patch("huggingface_hub.HfApi", return_value = _fake_api(False)), \
         mock.patch.object(type(m), "push_to_hub") as push:
        with pytest.raises(RuntimeError, match = "already exists and is public"):
            m.push_to_hub_merged("me/existing", save_method = "lora", token = "x", private = True)
    push.assert_not_called()


def test_private_push_stops_when_the_hub_does_not_answer():
    L = _loader()
    m = _model(L)
    api = _fake_api(True)
    api.repo_info.side_effect = OSError("network down")
    with mock.patch("huggingface_hub.HfApi", return_value = api), mock.patch.object(type(m), "push_to_hub") as push:
        with pytest.raises(RuntimeError, match = "did not say whether"):
            m.push_to_hub_merged("me/existing", save_method = "lora", token = "x", private = True)
        push.assert_not_called()
        m.push_to_hub_merged("me/existing", save_method = "lora", token = "x")
    push.assert_called_once()


def test_private_push_with_a_token_that_may_not_create_repos():
    L = _loader()
    m = _model(L)
    api = _fake_api(True)
    api.create_repo.side_effect = OSError("403")
    with mock.patch("huggingface_hub.HfApi", return_value = api), mock.patch.object(type(m), "push_to_hub") as push:
        m.push_to_hub_merged("me/existing", save_method = "lora", token = "x", private = True)
    push.assert_called_once()


def test_private_push_names_why_a_missing_repo_could_not_be_created():
    L = _loader()
    m = _model(L)
    api = _fake_api(True)
    api.create_repo.side_effect = denied = OSError("403: no right to create a model under this namespace")
    api.repo_info.side_effect = OSError("404")
    with mock.patch("huggingface_hub.HfApi", return_value = api), mock.patch.object(type(m), "push_to_hub") as push:
        with pytest.raises(RuntimeError, match = "did not say whether") as raised:
            m.push_to_hub_merged("org/missing", save_method = "lora", token = "x", private = True)
    assert raised.value.__cause__ is denied
    push.assert_not_called()


@pytest.mark.parametrize("private", [None, False])
def test_push_without_private_asks_the_hub_nothing(private):
    with mock.patch("huggingface_hub.HfApi") as api:
        _loader()._refuse_public_repo_for_private_push("me/existing", "x", private)
    api.assert_not_called()


def test_private_push_to_private_repo_and_public_push_unchanged():
    L = _loader()
    m = _model(L)
    with mock.patch("huggingface_hub.HfApi", return_value = _fake_api(True)), \
         mock.patch.object(type(m), "push_to_hub") as push:
        m.push_to_hub_merged("me/existing", save_method = "lora", token = "x", private = True)
        m.push_to_hub_merged("me/existing", save_method = "lora", token = "x", private = None)
    assert push.call_count == 2


def test_peft_lora_save_is_adapter_only(tmp_path):
    from peft import LoraConfig, get_peft_model
    L = _loader()
    p = get_peft_model(AutoModelForCausalLM.from_pretrained(TINY), LoraConfig(r = 4, target_modules = ["q_proj"]))
    L.FastCPUModel._attach(p)
    p.save_pretrained_merged(str(tmp_path), save_method = "lora")
    files = sorted(os.listdir(tmp_path))
    assert "adapter_model.safetensors" in files and "model.safetensors" not in files, files


def _upload(files, save_method = "merged_16bit", **push):
    """Pushes into a repo that holds files {name: commit number}."""
    L = _loader()
    m = _model(L)
    api = _fake_api(True)
    api.list_repo_tree.side_effect = lambda repo, expand, revision = None: [
        types.SimpleNamespace(path = n, last_commit = types.SimpleNamespace(date = date)) for n, date in files.items()
    ]
    info = types.SimpleNamespace(pr_revision = "refs/pr/3", repo_url = types.SimpleNamespace(repo_id = "me/existing"))
    with mock.patch("huggingface_hub.HfApi", return_value = api), mock.patch.object(type(m), "push_to_hub", return_value = info):
        assert m.push_to_hub_merged("existing", save_method = save_method, token = "x", **push) == "existing"
    return api


@pytest.mark.parametrize("files, told", [
    ({"model.safetensors": 1, "model.safetensors.index.json": 2}, "me/existing still holds model.safetensors"),
    ({"model.safetensors": 1, "pytorch_model.bin": 2}, "me/existing still holds model.safetensors"),
    ({"model.safetensors": 2, "adapter_config.json": 1}, "me/existing still holds a LoRA adapter"),
    ({"model.safetensors": 2, "pytorch_model.bin": 1, "model.safetensors.index.json": 1}, None),
    # The same index as before: only the shards are committed again.
    ({"model.safetensors": 2, "model.safetensors.index.json": 1, "model-00001-of-00002.safetensors": 3},
     "me/existing still holds model.safetensors"),
    ({"pytorch_model.bin": 2, "model.safetensors.index.json": 1, "model-00001-of-00002.safetensors": 3}, None),
    ({"model.safetensors": 1}, None),
    ({}, None),
])
def test_a_merged_push_names_old_files_that_are_still_loaded(capsys, files, told):
    api = _upload(files)
    out = capsys.readouterr().out
    assert out.count("still holds") == bool(told) and (told or "") in out
    api.delete_file.assert_not_called()
    api.create_commit.assert_not_called()
    api.list_repo_tree.assert_called_once()


def test_old_files_are_looked_for_where_the_push_went(capsys):
    old = {"model.safetensors": 1, "model.safetensors.index.json": 2, "adapter_config.json": 1}
    assert _upload(old, create_pr = True).list_repo_tree.call_args.kwargs["revision"] == "refs/pr/3"
    assert _upload(old, revision = "dev").list_repo_tree.call_args.kwargs["revision"] == "dev"
    capsys.readouterr()
    _upload(old, save_method = "lora").list_repo_tree.assert_not_called()
    assert "still holds" not in capsys.readouterr().out


def test_a_push_does_not_fail_when_the_hub_cannot_be_asked_afterwards():
    with mock.patch("huggingface_hub.HfApi", side_effect = OSError("network down")):
        _loader()._say_what_stays_on_the_hub("me/existing")
