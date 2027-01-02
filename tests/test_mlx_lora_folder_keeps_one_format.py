# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import shutil
import types
from pathlib import Path

import pytest

from mlx_simulation import mlx_is_simulated

mx = pytest.importorskip("mlx.core")
if mlx_is_simulated():
    pytest.skip(reason = "Needs native MLX, not the torch shim", allow_module_level = True)
import huggingface_hub
from mlx.utils import tree_flatten, tree_unflatten

from unsloth_zoo.mlx.loader import FastMLXModel
from unsloth_zoo.mlx.peft_interop import detect_adapter_format

CONFIG = dict(
    model_type = "llama", architectures = ["LlamaForCausalLM"], hidden_size = 64, num_hidden_layers = 2, intermediate_size = 128,
    num_attention_heads = 4, num_key_value_heads = 2, rms_norm_eps = 1e-6, vocab_size = 128, tie_word_embeddings = False,
    max_position_embeddings = 128, torch_dtype = "float32",
)
TOKENS = [[3, 17, 42, 9, 7, 21]]


@pytest.fixture
def base(tmp_path):
    from mlx_lm.models import llama
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    mx.random.seed(3407)
    folder = tmp_path / "base"
    folder.mkdir()
    PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t0")), unk_token = "t0", eos_token = "t1",
    ).save_pretrained(folder)
    (folder / "config.json").write_text(json.dumps(CONFIG), encoding = "utf-8")
    weights = dict(tree_flatten(llama.Model(llama.ModelArgs.from_dict(CONFIG)).parameters()))
    mx.save_safetensors(str(folder / "model.safetensors"), weights, metadata = {"format": "pt"})
    return folder


def _load(folder):
    return FastMLXModel.from_pretrained(str(folder), max_seq_length = 64, load_in_4bit = False, dtype = "float32")


def _train(model):
    model.update(tree_unflatten([
        (k, mx.random.normal(v.shape) * 0.1) for k, v in tree_flatten(model.trainable_parameters()) if "lora_" in k
    ]))


def _lora(base, **kwargs):
    model, tokenizer = _load(base)
    model = FastMLXModel.get_peft_model(model, **{**dict(
        r = 4, lora_alpha = 8, target_modules = ["q_proj", "up_proj"], use_gradient_checkpointing = False), **kwargs})
    _train(model)
    return model, tokenizer


def _logits(model):
    return mx.array(model(mx.array(TOKENS))).astype(mx.float32)


def _peft_logits(base, folder):
    peft, torch = pytest.importorskip("peft"), pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM

    model = peft.PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, dtype = torch.float32), folder)
    with torch.no_grad():
        return mx.array(model(torch.tensor(TOKENS)).logits.numpy())


def _same(a, b):
    return mx.abs(a - b).max().item() < 1e-3


@pytest.fixture
def old(base, tmp_path):
    model, _ = _lora(base)
    folder = tmp_path / "lora"
    model.save_lora_adapters(str(folder), adapter_format = "peft")
    assert detect_adapter_format(folder) == "peft" and _same(_peft_logits(base, folder), _logits(model))
    return folder, _logits(model)


def _trainer(model, tokenizer, output_dir, **kwargs):
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    args = MLXTrainingConfig(output_dir = str(output_dir), per_device_train_batch_size = 1, gradient_accumulation_steps = 1,
                             learning_rate = 0.05, logging_steps = 1, warmup_steps = 0, **{"max_steps": 2, **kwargs})
    return MLXTrainer(model = model, tokenizer = tokenizer, args = args,
                      train_dataset = [{"text": " ".join(f"t{i + j}" for j in range(2, 12))} for i in range(8)])


SAVES = {
    "save_pretrained": lambda model, tokenizer, folder: model.save_pretrained(str(folder)),
    "save_pretrained_merged": lambda model, tokenizer, folder: model.save_pretrained_merged(str(folder), tokenizer, save_method = "lora"),
    "save_lora_adapters": lambda model, tokenizer, folder: model.save_lora_adapters(str(folder)),
    "save_model": lambda model, tokenizer, folder: _trainer(model, tokenizer, folder).save_model(),
}


@pytest.mark.parametrize("save", SAVES)
def test_a_peft_folder_keeps_its_format(base, old, capsys, save):
    folder, before = old
    model, tokenizer = _load(folder)
    assert _same(_logits(model), before)
    _train(model)
    SAVES[save](model, tokenizer, folder)
    assert capsys.readouterr().out.count("in the PEFT format, because") == 1
    assert detect_adapter_format(folder) == "peft" and not list(folder.glob("*.tmp*"))
    assert not _same(_logits(model), before)
    assert _same(_logits(_load(folder)[0]), _logits(model)) and _same(_peft_logits(base, folder), _logits(model))


@pytest.mark.parametrize("save", ("save_pretrained", "save_model", "save_lora_adapters"))
def test_plain_transformers_opens_a_peft_folder_after_a_save(base, old, save):
    pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    folder, _ = old
    shutil.copy(base / "config.json", folder)
    model, tokenizer = _load(folder)
    SAVES[save](model, tokenizer, folder)
    assert not (folder / "config.json").exists()
    config = folder / "adapter_config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "base_model_name_or_path": str(base)}))
    assert any("lora_A" in name for name, _ in AutoModelForCausalLM.from_pretrained(folder).named_parameters())


OWN = ("generation_config.json", "special_tokens_map.json", "tokenizer.model")


@pytest.mark.parametrize("save", ("save_pretrained", "save_model"))
def test_a_folder_of_another_model_is_like_a_new_one(base, tmp_path, save):
    (base / "generation_config.json").write_text('{"eos_token_id": 1}')
    new, used, mine, whole = (tmp_path / name for name in ("new", "used", "mine", "whole"))
    other = json.dumps({"model_type": "qwen3", "eos_token_id": [7, 8]})
    for folder, files in ((used, ("config.json", "notes.json", *OWN)), (mine, ("config.json",)), (whole, ("config.json", "model.safetensors"))):
        folder.mkdir()
        for name in files: (folder / name).write_text('{"lr": 1}' if folder is mine else other)
    model, tokenizer = _lora(base)
    for folder in (new, used, mine, whole): SAVES[save](model, tokenizer, folder)

    def read(folder): return {path.name: path.read_text() for path in folder.glob("*.json*")}

    left = read(used)
    assert left.pop("notes.json") == other and json.loads(left.pop("config.json")) == CONFIG
    assert json.loads(left.pop("generation_config.json")) == {"eos_token_id": 1}
    first = read(new)
    assert left == {name: text for name, text in first.items() if name not in ("config.json", "generation_config.json")}
    assert not (used / "tokenizer.model").exists() and ("config.json" in first) == (save == "save_model")
    assert read(mine)["config.json"] == '{"lr": 1}' and read(whole)["config.json"] == other


@pytest.mark.parametrize("save", ("save_pretrained", "save_model", "merged_16bit"))
def test_a_named_template_of_another_model_is_gone(base, tmp_path, save):
    from transformers import AutoTokenizer

    model, tokenizer = _lora(base)
    folder = tmp_path / "used"
    other = AutoTokenizer.from_pretrained(base)
    other.chat_template = {"default": "OLD", "tool_use": "OLD TOOLS"}
    other.save_pretrained(folder)
    (folder / "additional_chat_templates" / "notes.txt").write_text("mine")
    tokenizer.chat_template = "NEW"
    if save == "merged_16bit":
        model.save_pretrained_merged(str(folder), tokenizer, save_method = save)
    else:
        SAVES[save](model, tokenizer, folder)
    assert AutoTokenizer.from_pretrained(folder).chat_template == "NEW"
    assert (folder / "additional_chat_templates" / "notes.txt").read_text() == "mine"


@pytest.mark.parametrize("save", ("save_pretrained", "save_model", "merged_16bit"))
def test_a_named_template_of_this_model_stays(base, tmp_path, save):
    from transformers import AutoTokenizer

    model, tokenizer = _lora(base)
    tokenizer.chat_template = templates = {"default": "NEW", "tool_use": "NEW TOOLS"}
    for _ in range(2):
        if save == "merged_16bit":
            model.save_pretrained_merged(str(tmp_path / "used"), tokenizer, save_method = save)
        else:
            SAVES[save](model, tokenizer, tmp_path / "used")
        assert AutoTokenizer.from_pretrained(tmp_path / "used").chat_template == templates


@pytest.mark.parametrize("whole", (False, True))
def test_save_lora_adapters_in_the_mlx_format_settles_the_config(base, tmp_path, whole):
    model, _ = _lora(base)
    other = '{"model_type": "qwen3"}'
    (tmp_path / "used").mkdir()
    for name in ("config.json", *(["model.safetensors"] if whole else [])): (tmp_path / "used" / name).write_text(other)
    model.save_lora_adapters(str(tmp_path / "used"))
    model.save_lora_adapters(str(tmp_path / "new"))
    assert json.loads((tmp_path / "used" / "config.json").read_text()) == (json.loads(other) if whole else CONFIG)
    assert not (tmp_path / "new" / "config.json").exists()


WHOLE = ("model-00001-of-00002.safetensors", "model.safetensors.index.json", "weights.npz", "tf_model.h5", "consolidated.00.pth",
         "pytorch_model-00001-of-00002.bin", "my-adapter.Q4_K_M.gguf")


@pytest.mark.parametrize("name", WHOLE)
@pytest.mark.parametrize("save", ("save_pretrained", "save_model", "save_lora_adapters"))
def test_a_lora_beside_a_whole_model_leaves_its_files(old, save, name):
    folder, _ = old
    files = {"config.json": '{"model_type": "qwen3"}', "generation_config.json": '{"eos_token_id": 7}', "tokenizer.model": "x", name: "x"}
    for file, text in files.items(): (folder / file).write_text(text)
    model, tokenizer = _load(folder)
    SAVES[save](model, tokenizer, folder)
    assert {file: (folder / file).read_text() for file in files} == files


@pytest.mark.parametrize("text", ('{"lr": 1}', "[1]", "lr: 1  # mine", '{"lr": 1,} // mine'))
def test_a_config_of_the_users_own_stays(old, text):
    folder, _ = old
    model, tokenizer = _load(folder)
    for save in ("save_pretrained", "save_model", "save_lora_adapters"):
        (folder / "config.json").write_text(text)
        SAVES[save](model, tokenizer, folder)
        assert (folder / "config.json").read_text() == text


@pytest.mark.parametrize("kind", ("checkpoint", "cut off", "empty", "link", "dead link"))
def test_an_earlier_config_goes(old, tmp_path, kind):
    folder, _ = old
    for name in ("optimizer_state.safetensors", "reference.safetensors", "training_args.bin", "optimizer.pt"): (folder / name).write_text("x")
    model, tokenizer = _load(folder)
    config, elsewhere = folder / "config.json", tmp_path / "elsewhere.json"
    elsewhere.write_text('{"model_type": "qwen3"}')
    for save in ("save_pretrained", "save_model", "save_lora_adapters"):
        if "link" in kind: config.symlink_to(elsewhere if kind == "link" else tmp_path / "gone.json")
        else: config.write_text({"cut off": '{"architectures": ["Qwen3For', "empty": ""}.get(kind, elsewhere.read_text()))
        SAVES[save](model, tokenizer, folder)
        assert not os.path.lexists(config) and elsewhere.read_text() == '{"model_type": "qwen3"}'


@pytest.mark.parametrize("save", ("save_pretrained", "save_model"))
def test_a_file_that_cannot_be_removed_stops_no_save(base, tmp_path, monkeypatch, save):
    (base / "generation_config.json").write_text('{"eos_token_id": 1}')
    folder, unlink = tmp_path / "used", Path.unlink
    folder.mkdir()
    for name in ("config.json", "generation_config.json"): (folder / name).write_text('{"model_type": "qwen3"}')
    model, tokenizer = _lora(base)

    def refuse(path, *args, **kwargs):
        if path.parent == folder and path.name.endswith("config.json"): raise PermissionError(path)
        unlink(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", refuse)
    SAVES[save](model, tokenizer, folder)
    assert (folder / "tokenizer.json").is_file() and _same(_logits(_load(folder)[0]), _logits(model))


def _left_aside(folder, aside, before, base):
    assert detect_adapter_format(aside) == "peft" and _same(_peft_logits(base, aside), before)
    return detect_adapter_format(folder) == "mlx"


@pytest.mark.parametrize("save", SAVES)
def test_a_lora_that_peft_cannot_hold_is_still_saved(base, old, capsys, monkeypatch, save):
    import unsloth_zoo.mlx.peft_interop as interop

    def refuse(*args, **kwargs): raise ValueError("PEFT cannot hold this LoRA")
    monkeypatch.setattr(interop, "convert_mlx_dir_to_peft", refuse)
    folder, before = old
    model, tokenizer = _lora(base)
    SAVES[save](model, tokenizer, folder)
    out = capsys.readouterr().out
    assert "PEFT cannot hold this LoRA" in out and f"{folder / 'earlier_peft_adapter'}" in out
    assert _left_aside(folder, folder / "earlier_peft_adapter", before, base)
    assert _same(_logits(_load(folder)[0]), _logits(model))


def test_the_mlx_format_on_request_moves_the_peft_lora_aside(base, old):
    folder, before = old
    model, tokenizer = _lora(base)
    model.save_pretrained(str(folder), adapter_format = "mlx")
    assert _left_aside(folder, folder / "earlier_peft_adapter", before, base)
    _train(model)
    model.save_pretrained(str(folder))
    assert _same(_logits(_load(folder)[0]), _logits(model)) and not (folder / "earlier_peft_adapter_2").exists()


def test_a_folder_that_an_earlier_version_mixed_is_put_right(base, old, tmp_path):
    folder, _ = old
    model, _ = _lora(base)
    model.save_pretrained(str(tmp_path / "mlx"))
    for name in ("adapters.safetensors", "adapter_config.json"): shutil.copy(tmp_path / "mlx" / name, folder / name)
    with pytest.raises(ValueError, match = "contains both"):
        detect_adapter_format(folder)
    model.save_pretrained(str(folder))
    assert detect_adapter_format(folder) == "mlx" and _same(_logits(_load(folder)[0]), _logits(model))


def test_training_into_a_peft_folder_checkpoints_and_resumes(base, old):
    folder, before = old
    shutil.copytree(folder, folder.parent / "checkpoint-2")
    shutil.move(folder.parent / "checkpoint-2", folder / "checkpoint-2")
    model, tokenizer = _load(folder)
    _trainer(model, tokenizer, folder, save_steps = 2).train()
    assert detect_adapter_format(folder) == "peft" and not _same(_logits(model), before)
    assert _same(_logits(_load(folder)[0]), _logits(model)) and _same(_peft_logits(base, folder), _logits(model))
    step = folder / "checkpoint-2"
    assert _left_aside(step, step / "earlier_peft_adapter", before, base)
    assert _same(_logits(_load(step)[0]), _logits(model))

    again, tokenizer = _load(folder)
    trainer = _trainer(again, tokenizer, folder, max_steps = 4, save_steps = 2)
    trainer.train(resume_from_checkpoint = str(step))
    assert trainer.state.global_step == 4 and detect_adapter_format(folder / "checkpoint-4") == "mlx"
    assert _same(_logits(_load(folder)[0]), _logits(again)) and not _same(_logits(again), _logits(model))


@pytest.fixture
def hub(tmp_path, monkeypatch):
    from huggingface_hub.utils import RepositoryNotFoundError, filter_repo_objects

    repo = tmp_path / "hub"

    class Api:
        listed, uploads, error = [], [], None

        def __init__(self, token = None): pass

        def whoami(self): return {"name": "me"}

        def create_repo(self, repo_id, **kwargs): return types.SimpleNamespace(repo_id = repo_id)

        def list_repo_files(self, repo_id, revision = None):
            self.listed.append((repo_id, revision))
            if self.error: raise self.error
            if not repo.exists(): raise RepositoryNotFoundError("404", response = types.SimpleNamespace(headers = {}, request = None))
            return [path.name for path in repo.iterdir()]

        def upload_folder(self, folder_path, allow_patterns = None, delete_patterns = None, **kwargs):
            self.uploads.append({"delete_patterns": delete_patterns, **kwargs})
            repo.mkdir(exist_ok = True)
            here = [path.name for path in repo.iterdir()]
            for name in filter_repo_objects(here, allow_patterns = delete_patterns) if delete_patterns else (): (repo / name).unlink()
            names = [path.name for path in Path(folder_path).iterdir() if path.is_file()]
            for name in filter_repo_objects(names, allow_patterns = allow_patterns): shutil.copy(Path(folder_path) / name, repo / name)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr("unsloth_zoo.hub_card.prepare_mlx_card", lambda *args: False)
    monkeypatch.chdir(tmp_path)
    return repo


PUSHES = {
    "push_to_hub": lambda model, tokenizer, **kwargs: model.push_to_hub("me/lora", **kwargs),
    "push_to_hub_merged": lambda model, tokenizer, **kwargs: model.push_to_hub_merged("me/lora", tokenizer, save_method = "lora", **kwargs),
    "save_pretrained": lambda model, tokenizer, **kwargs: model.save_pretrained("mine", push_to_hub = True, repo_id = "me/lora", **kwargs),
}


@pytest.mark.parametrize("push", PUSHES)
def test_a_hub_repo_keeps_its_format(base, old, hub, push):
    model, tokenizer = _lora(base)
    PUSHES[push](model, tokenizer)
    assert detect_adapter_format(hub) == "mlx" and _same(_logits(_load(hub)[0]), _logits(model))
    shutil.rmtree(hub)
    shutil.copytree(old[0], hub)
    _train(model)
    PUSHES[push](model, tokenizer)
    assert detect_adapter_format(hub) == "peft"
    assert _same(_logits(_load(hub)[0]), _logits(model)) and _same(_peft_logits(base, hub), _logits(model))
    if push == "save_pretrained":
        assert detect_adapter_format("mine") == "mlx" and _same(_logits(_load("mine")[0]), _logits(model))

    shutil.rmtree(hub)
    model.save_pretrained(str(hub))
    shutil.rmtree("mine", ignore_errors = True)
    shutil.copytree(old[0], "mine")
    _train(model)
    PUSHES[push](model, tokenizer)
    assert detect_adapter_format(hub) == "mlx" and _same(_logits(_load(hub)[0]), _logits(model))
    assert all(upload["delete_patterns"] in (None, ["adapters.safetensors"]) for upload in huggingface_hub.HfApi.uploads)
    if push == "save_pretrained":
        assert detect_adapter_format("mine") == "peft" and _same(_peft_logits(base, "mine"), _logits(model))


@pytest.mark.parametrize("why", ["on request", "peft cannot hold it", "the repo could not be read"])
def test_a_push_in_the_mlx_format_deletes_no_peft_lora(base, old, hub, capsys, monkeypatch, why):
    import unsloth_zoo.mlx.peft_interop as interop

    shutil.copytree(old[0], hub)
    weights = (hub / "adapter_model.safetensors").read_bytes()
    model, tokenizer = _lora(base)
    if why == "the repo could not be read": huggingface_hub.HfApi.error = OSError("503")
    if why == "peft cannot hold it":
        def refuse(*args, **kwargs): raise ValueError("PEFT cannot hold this LoRA")
        monkeypatch.setattr(interop, "convert_mlx_dir_to_peft", refuse)
    model.push_to_hub("me/lora", create_pr = True, revision = "other", **({"adapter_format": "mlx"} if why == "on request" else {}))
    assert huggingface_hub.HfApi.listed == [("me/lora", "other")]
    upload, = huggingface_hub.HfApi.uploads
    assert upload["create_pr"] and upload["revision"] == "other" and upload["delete_patterns"] is None
    assert (hub / "adapter_model.safetensors").read_bytes() == weights
    out = capsys.readouterr().out
    assert ("Could not check whether me/lora holds a LoRA already: 503" if huggingface_hub.HfApi.error else "in me/lora were left there") in out
    assert _same(_logits(_load(hub)[0]), _logits(model))
    _train(model)
    huggingface_hub.HfApi.error = None
    model.push_to_hub("lora")
    assert huggingface_hub.HfApi.listed[-1] == ("me/lora", None) and (hub / "adapter_model.safetensors").read_bytes() == weights
    assert _same(_logits(_load(hub)[0]), _logits(model))


def test_the_hub_is_read_only_for_a_push(base, old, hub, tmp_path):
    model, tokenizer = _lora(base)
    for save in SAVES.values():
        save(model, tokenizer, old[0])
    model.save_pretrained(str(tmp_path / "new"))
    assert not huggingface_hub.HfApi.listed
    model.push_to_hub("me/lora", adapter_format = "peft")
    assert not huggingface_hub.HfApi.listed and detect_adapter_format(hub) == "peft"


def _adapter_files(folder):
    return {str(file.relative_to(folder)): file.read_bytes() for file in folder.rglob("adapter*") if file.is_file()}


@pytest.mark.parametrize("fails", ["disk full", "interrupt at the first move", "interrupt at the second move"])
def test_a_save_that_stops_halfway_loses_no_lora(base, old, monkeypatch, fails):
    from unsloth_zoo.mlx import utils

    folder, before = old
    files = _adapter_files(folder)
    model, _ = _load(folder)
    _train(model)
    with monkeypatch.context() as patch:
        if fails == "disk full":
            def full(*args, **kwargs): raise OSError("No space left on device")
            patch.setattr(utils.mx, "save_safetensors", full)
            error = OSError
        else:
            moves, replace, error = [], utils.os.replace, KeyboardInterrupt

            def stop(source, target):
                if Path(target).parent.name == "earlier_peft_adapter":
                    moves.append(target)
                    if len(moves) == (1 if "first" in fails else 2): raise KeyboardInterrupt
                replace(source, target)
            patch.setattr(utils.os, "replace", stop)
        with pytest.raises(error):
            model.save_pretrained(str(folder), adapter_format = "mlx")
    now = _adapter_files(folder)
    assert set(files.values()) <= set(now.values())
    if fails == "disk full":
        assert now == files
    else:
        written = mx.load(str(folder / "adapters.safetensors"))
        assert all(mx.array_equal(written[k], v).item() for k, v in tree_flatten(model.trainable_parameters()) if "lora_" in k)
    model.save_pretrained(str(folder))
    assert set(files.values()) <= set(_adapter_files(folder).values()) or detect_adapter_format(folder) == "peft"
    assert _same(_logits(_load(folder)[0]), _logits(model))


@pytest.mark.parametrize("rank", [4, 8])
def test_an_interrupt_in_a_peft_save_keeps_the_new_weights(base, old, monkeypatch, rank):
    from unsloth_zoo.mlx import utils

    folder, _ = old
    for path in folder.glob("adapter_*"): path.chmod(0o640)
    model, _ = _load(folder) if rank == 4 else _lora(base, r = rank, lora_alpha = 4)
    _train(model)
    replace = utils.os.replace

    def stop(source, target):
        replace(source, target)
        if Path(target).parent == folder: raise KeyboardInterrupt
    with monkeypatch.context() as patch:
        patch.setattr(utils.os, "replace", stop)
        with pytest.raises(KeyboardInterrupt):
            model.save_pretrained(str(folder))
    assert _same(_peft_logits(base, folder), _logits(model)) and not list(folder.glob("*.tmp*"))
    if os.name != "nt":
        assert {path.stat().st_mode & 0o777 for path in folder.glob("adapter_*")} == {0o640}


LOADS = {
    "4bit": {}, "8bit": dict(load_in_4bit = False, load_in_8bit = True), "full": dict(load_in_4bit = False),
    "4bit in groups of 32": dict(q_bits = 4, q_group_size = 32),
}


@pytest.mark.parametrize("earlier", [True, False])
@pytest.mark.parametrize("how", LOADS)
def test_a_peft_lora_reloads_on_the_base_it_was_trained_on(base, old, tmp_path, how, earlier):
    def load(folder, **kwargs):
        return FastMLXModel.from_pretrained(str(folder), max_seq_length = 64, dtype = "float32", **kwargs)[0]

    folder = old[0] if earlier else tmp_path / "new"
    model = load(base, **LOADS[how])
    model = FastMLXModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "up_proj"], use_gradient_checkpointing = False)
    _train(model)
    model.save_pretrained(str(folder), **({} if earlier else {"adapter_format": "peft"}))
    assert detect_adapter_format(folder) == "peft"
    want = _logits(model)
    assert _same(_logits(load(folder)), want) and _same(_logits(load(folder, **LOADS[how])), want)
    assert _same(_logits(load(folder, quantization_config = None, q_bits = None)), want)
    # Notebooks write out the defaults.
    off = dict.fromkeys(["load_in_8bit", "load_in_16bit", "load_in_fp8", "full_finetuning", "force_requantize"], False)
    assert _same(_logits(load(folder, **off)), want)
    assert _same(_logits(load(folder, load_in_4bit = True)), want) == (how == "4bit")
    assert _same(_logits(load(folder, load_in_4bit = False)), want) == (how == "full")
    if how == "full":
        assert _same(_peft_logits(base, folder), want)


@pytest.mark.parametrize("name", ["quantize_modules", "modules_to_quantize", "mlx_quantize_modules"])
def test_the_modules_the_caller_names_decide(old, name):
    folder, want = old
    model = FastMLXModel.from_pretrained(str(folder), max_seq_length = 64, dtype = "float32", **{name: ["q_proj"]})[0]
    quantized = {path.split(".")[-2] for path, module in model.named_modules() if hasattr(module, "bits")}
    assert quantized == {"q_proj"} and not _same(_logits(model), want)


def test_a_peft_lora_from_elsewhere_loads_in_4bit_as_before(base, old):
    folder, _ = old
    weights = folder / "adapter_model.safetensors"
    tensors, saved = mx.load(str(weights), return_metadata = True)
    assert saved["format"] == "pt" and "unsloth_mlx_base_quantization" in saved
    assert set(json.loads((folder / "adapter_config.json").read_text())) <= set(pytest.importorskip("peft").LoraConfig().to_dict())
    mx.save_safetensors(str(weights), dict(tensors), metadata = {"format": "pt"})
    load = lambda **kwargs: _logits(FastMLXModel.from_pretrained(str(folder), max_seq_length = 64, dtype = "float32", **kwargs)[0])
    assert _same(load(), load(load_in_4bit = True)) and not _same(load(), load(load_in_4bit = False))


def test_a_merged_push_leaves_the_earlier_lora_out(base, old):
    from huggingface_hub.utils import filter_repo_objects
    from unsloth_zoo.mlx.push_files import files_not_to_push

    folder, _ = old
    _lora(base)[0].save_pretrained(str(folder), adapter_format = "mlx")
    names = [str(file.relative_to(folder)) for file in folder.rglob("*") if file.is_file()]
    assert any(name.startswith("earlier_peft_adapter") for name in names)
    left = filter_repo_objects(names, ignore_patterns = files_not_to_push(folder, set()))
    assert not [name for name in left if name.startswith("earlier_peft_adapter")]


def test_a_new_folder_is_saved_as_before(base, tmp_path, capsys):
    model, tokenizer = _lora(base)
    for name, save in SAVES.items():
        save(model, tokenizer, tmp_path / name)
        assert detect_adapter_format(tmp_path / name) == "mlx" and _same(_logits(_load(tmp_path / name)[0]), _logits(model))
    assert "PEFT" not in capsys.readouterr().out


def test_resume_finds_a_zero_padded_checkpoint(base, tmp_path):
    model, tokenizer = _lora(base)
    _trainer(model, tokenizer, tmp_path / "out", max_steps = 2, save_steps = 2).train()
    (tmp_path / "out" / "checkpoint-2").rename(tmp_path / "out" / "checkpoint-000002")
    model, tokenizer = _lora(base)
    trainer = _trainer(model, tokenizer, tmp_path / "out", max_steps = 3)
    trainer.train(resume_from_checkpoint = True)
    assert trainer.state.global_step == 3 and [x["step"] for x in trainer.state.log_history if "loss" in x][-1] == 3
    assert Path(trainer._resume_from_checkpoint).name == "checkpoint-000002"

    from unsloth_zoo.mlx.trainer import _checkpoint_folder

    (tmp_path / "out" / "checkpoint-2").mkdir()
    assert Path(_checkpoint_folder(tmp_path / "out", 2)).name == "checkpoint-2"
