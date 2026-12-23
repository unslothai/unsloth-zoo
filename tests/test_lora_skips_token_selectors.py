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

"""LoRA stays off sparse attention indexers: they pick tokens with an integer top-k, so an adapter there gets no
gradient, and DDP without unused-parameter search stops on step 2 waiting for it."""
import os
import re
import subprocess
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _token_selector_models import REAL, build, plain_lora  # noqa: E402

DEFAULT = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MODELS = ["own", *REAL]


def _model(name):
    model = build(name)
    if model is None:
        pytest.skip(f"this transformers has no {name}")
    return model


def _linears(model):
    return {name for name, module in model.named_modules() if isinstance(module, nn.Linear)}


def _regex_picks(model, targets):
    from unsloth_zoo.peft_utils import get_peft_regex
    regex = get_peft_regex(model, finetune_vision_layers = False, target_modules = targets)
    return {name for name in _linears(model) if re.fullmatch(regex, name)}


def _cpu_lora(model, targets, **kwargs):
    from unsloth_zoo.cpu.loader import FastCPUModel
    return FastCPUModel.get_peft_model(model, r = 4, target_modules = targets, use_gradient_checkpointing = False, **kwargs)


def _wrapped(model):
    return {name.split(".lora_A.")[0].replace("base_model.model.", "", 1)
            for name, _ in model.named_parameters() if ".lora_A." in name}


def _indexers(names):
    return {name for name in names if ".indexer." in name}


@pytest.mark.parametrize("targets", [None, DEFAULT], ids = ["auto", "default list"])
@pytest.mark.parametrize("name", MODELS)
def test_regex_leaves_the_indexer_out(name, targets):
    model = _model(name)
    assert _indexers(_linears(model))
    picked = _regex_picks(model, targets)
    assert picked and not _indexers(picked), sorted(picked)


def test_deepseek_v4_outer_compressor_still_learns():
    model = _model("deepseek_v4")
    picked = _regex_picks(model, None)
    assert {"model.layers.0.self_attn.compressor.kv_proj", "model.layers.0.self_attn.compressor.gate_proj"} <= picked


@pytest.mark.parametrize("targets", [None, "all-linear", DEFAULT, r".*\.(q_proj|k_proj|v_proj|gate_proj|up_proj|down_proj|weights_proj)"],
                         ids = ["auto", "all-linear", "default list", "regex"])
@pytest.mark.parametrize("name", ["own", "glm_moe_dsa", "minimax_m3_vl"])
def test_cpu_get_peft_model_trains_only_layers_that_learn(name, targets):
    if name != "own" and isinstance(targets, str) and targets != "all-linear":
        targets = targets.replace("|weights_proj", "")
    model = _cpu_lora(_model(name), targets)
    wrapped = _wrapped(model)
    if isinstance(targets, str) and "weights_proj" in targets:
        # Only the indexer has a weights_proj, and the pattern spells it out.
        assert {x.rsplit(".", 1)[1] for x in _indexers(wrapped)} == {"weights_proj"}
        return
    assert wrapped and not _indexers(wrapped), sorted(wrapped)
    ids = torch.randint(5, 60, (2, 24))
    model(input_ids = ids, labels = ids)["loss"].backward()
    dead = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None and "vision" not in n
            and "projector" not in n]
    assert not dead, dead


@pytest.mark.parametrize("route", ["regex", "cpu"])
@pytest.mark.parametrize("targets, expected", [
    (["q_proj", "weights_proj"], {"weights_proj"}),
    (["v_proj", "indexer.q_proj"], {"q_proj"}),
], ids = ["leaf only the indexer has", "path through the indexer"])
def test_naming_the_indexer_keeps_it_with_a_warning(route, targets, expected, monkeypatch):
    if route == "regex" and "indexer.q_proj" in targets:
        pytest.skip("get_peft_regex reads every entry as a leaf name")
    from unsloth_zoo import peft_utils
    warnings = []
    monkeypatch.setattr(peft_utils.logger, "warning", lambda message, *a, **k: warnings.append(message))
    model = _model("own")
    picked = _regex_picks(model, targets) if route == "regex" else _wrapped(_cpu_lora(model, targets))
    assert {x.rsplit(".", 1)[1] for x in _indexers(picked)} == expected, sorted(picked)
    assert len(picked) == 4, sorted(picked)
    assert any("will not train" in message for message in warnings), warnings


def test_all_linear_is_read_in_any_case():
    # PEFT lowercases it too.
    wrapped = _wrapped(_cpu_lora(_model("own"), "All-Linear"))
    assert wrapped and not _indexers(wrapped), sorted(wrapped)


def test_caller_exclude_modules_is_kept():
    wrapped = _wrapped(_cpu_lora(_model("own"), ["q_proj", "k_proj", "v_proj"], exclude_modules = ["v_proj"]))
    assert {x.rsplit(".", 1)[1] for x in wrapped} == {"q_proj", "k_proj"} and not _indexers(wrapped), sorted(wrapped)


def test_adapter_saved_with_the_indexer_still_loads(tmp_path):
    from peft import PeftModel
    old = plain_lora(_model("own"), ["q_proj", "k_proj"])
    assert _indexers(_wrapped(old))
    with torch.no_grad():
        for name, p in old.named_parameters():
            if ".lora_B." in name:
                p.fill_(0.01)
    old.save_pretrained(tmp_path)
    new = PeftModel.from_pretrained(_model("own"), tmp_path, is_trainable = True)
    assert _cpu_lora(new, ["q_proj", "k_proj"]) is new
    assert _wrapped(new) == _wrapped(old)
    ids = torch.arange(5, 21)[None]
    assert torch.equal(new(input_ids = ids)["logits"], old(input_ids = ids)["logits"])


_RANK = """
import os, sys
import torch
import torch.distributed as dist
sys.path.insert(0, sys.argv[1])
from _token_selector_models import build, plain_lora
from unsloth_zoo.peft_utils import get_peft_regex
torch.set_num_threads(1)
dist.init_process_group("gloo")
model = build("own")
model = plain_lora(model, get_peft_regex(model))
ddp = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters = False)
opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 0.1)
for step in range(3):
    ids = torch.randint(5, 60, (2, 16), generator = torch.Generator().manual_seed(10 * step + dist.get_rank()))
    ddp(input_ids = ids, labels = ids)["loss"].backward()
    opt.step()
    opt.zero_grad()
print("RANK_OK", flush = True)
dist.barrier()
os._exit(0)
"""


def test_two_rank_ddp_passes_step_2(tmp_path):
    from _rendezvous_port import free_port
    script = tmp_path / "rank.py"
    script.write_text(_RANK, encoding = "utf-8")
    env = {k: v for k, v in os.environ.items()
           if k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")}
    here = os.path.dirname(os.path.abspath(__file__))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.dirname(here), env.get("PYTHONPATH")]))
    env.update(CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1", UNSLOTH_IS_PRESENT = "1")
    command = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_addr", "127.0.0.1",
               "--master_port", str(free_port()), str(script), here]
    # Its own session: a rank left waiting for its peer must not outlive the test.
    child = subprocess.Popen(command, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, env = env,
                             start_new_session = True)
    try:
        out, _ = child.communicate(timeout = 240)
    finally:
        if child.poll() is None:
            os.killpg(child.pid, 9)
    assert child.returncode == 0 and out.count("RANK_OK") == 2, out[-4000:]
