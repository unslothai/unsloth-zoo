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

"""Context parallel evaluation on the CPU backend with TRL < 1.3: each rank holds a slice of every sequence, and
TRL's entropy is a per-rank mean. A slice holding only padding must not turn the metric into NaN, and unequal
slices must be weighted by their attended tokens, matching a full-sequence fp64 reference."""

import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
    pytest.skip("needs torch.distributed with gloo", allow_module_level = True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ZOO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_WORKER = textwrap.dedent(
    r"""
    import collections, datetime, inspect, json, os, sys, types
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, sys.argv[1])
    out_path = sys.argv[2]
    import torch
    import torch.distributed as dist
    import trl
    from trl.trainer import sft_trainer
    import unsloth_zoo
    from unsloth_zoo.cpu.trainer import _patch_sft_compute_loss

    assert os.path.realpath(unsloth_zoo.__file__).startswith(os.path.realpath(sys.argv[1])), unsloth_zoo.__file__
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout = datetime.timedelta(seconds = 120))
    rank, world = dist.get_rank(), dist.get_world_size()
    code = inspect.unwrap(sft_trainer.SFTTrainer.compute_loss).__code__
    if "entropy_from_logits" not in code.co_names or "entropy_sum" in code.co_varnames:
        # TRL >= 1.3 reduces entropy sums before dividing.
        if rank == 0:
            json.dump({"skip": trl.__version__}, open(out_path, "w"))
        sys.exit(0)

    V, B, L = 32, 2, 8

    class Toy(torch.nn.Module):
        # Position independent, so a slice's logits equal the full sequence's logits over that slice.
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.emb = torch.nn.Embedding(V, 16)
            self.head = torch.nn.Linear(16, V)

        def forward(self, input_ids, attention_mask = None, labels = None, shift_labels = None, **kwargs):
            from transformers.modeling_outputs import CausalLMOutput
            logits = self.head(self.emb(input_ids))
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), shift_labels.flatten(), ignore_index = -100)
            return CausalLMOutput(loss = loss, logits = logits)

    def gather(tensor):
        parts = [torch.empty_like(tensor) for _ in range(world)]
        dist.all_gather(parts, tensor.contiguous())
        return torch.stack(parts)

    class SFT(trl.SFTTrainer):
        pass

    _patch_sft_compute_loss(SFT)
    model = Toy().eval()
    trainer = object.__new__(SFT)
    trainer.__dict__.update(
        model = model, label_smoother = None, compute_loss_func = None, model_accepts_loss_kwargs = False,
        num_virtual_tokens = 0, aux_loss_enabled = False, _total_train_tokens = 0, _tp_size = 1,
        _metrics = {"train": collections.defaultdict(list), "eval": collections.defaultdict(list)},
        args = types.SimpleNamespace(use_liger_kernel = False, loss_type = "nll", average_tokens_across_devices = False, past_index = -1),
        accelerator = types.SimpleNamespace(gather_for_metrics = gather, gather = gather, unwrap_model = lambda m: m,
                                            parallelism_config = None, num_processes = world),
        _context_parallel_manager = types.SimpleNamespace(size = world, backend = "ulysses",
                                                          mesh = types.SimpleNamespace(get_group = lambda: dist.group.WORLD)),
    )
    result = {}
    # Right padded rows; "padonly" leaves the second slice of every row without attended tokens.
    for case, lengths in {"padonly": (3, 2), "unequal": (7, 3), "full": (8, 8)}.items():
        g = torch.Generator().manual_seed(1)
        ids = torch.randint(3, V, (B, L), generator = g)
        with torch.no_grad():
            follow = model.head(model.emb.weight).argmax(-1)
        for t in range(1, L, 2):
            # Every other target is the model's own prediction, so the accuracy is neither 0 nor 1.
            ids[:, t] = follow[ids[:, t - 1]]
        mask = (torch.arange(L) < torch.tensor(lengths)[:, None]).long()
        ids = ids.masked_fill(mask == 0, 1)
        labels = ids.masked_fill(mask == 0, -100)
        shifted = torch.nn.functional.pad(labels[:, 1:], (0, 1), value = -100)
        cut = slice(rank * L // world, (rank + 1) * L // world)
        inputs = dict(input_ids = ids[:, cut], attention_mask = mask[:, cut], labels = labels[:, cut], shift_labels = shifted[:, cut])
        with torch.no_grad():
            stock = model(**inputs).loss
            loss = trainer.compute_loss(model, dict(inputs))
            logits = Toy().double()(ids, shift_labels = shifted).logits
        lp = torch.log_softmax(logits, -1)
        entropy = -(lp.exp() * lp).sum(-1)
        valid = shifted != -100
        result[case] = dict(
            entropy = trainer._metrics["eval"]["entropy"][-1],
            accuracy = trainer._metrics["eval"]["mean_token_accuracy"][-1],
            ref_entropy = float((entropy * mask).sum() / mask.sum()),
            ref_accuracy = float(((logits.argmax(-1) == shifted) & valid).sum() / valid.sum()),
            loss_same = bool(torch.equal(loss, stock) or (loss.isnan() and stock.isnan())),
        )
    json.dump(result, open(out_path + f".{rank}", "w"))
    dist.destroy_process_group()
    """
)


def test_cp_eval_entropy_matches_full_sequence(tmp_path):
    from _rendezvous_port import free_port

    script = tmp_path / "worker.py"
    script.write_text(_WORKER)
    out = tmp_path / "result.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1", OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1")
    done = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node=2", f"--master-port={free_port()}",
         str(script), ZOO, str(out)],
        capture_output = True, text = True, timeout = 600, env = env, cwd = str(tmp_path),
    )
    assert done.returncode == 0, f"{done.stdout[-3000:]}\n{done.stderr[-5000:]}"
    if out.exists():
        pytest.skip(f"TRL {json.loads(out.read_text())['skip']} reduces entropy sums itself")
    for rank in (0, 1):
        result = json.loads((tmp_path / f"result.json.{rank}").read_text())
        for case, r in result.items():
            assert abs(r["entropy"] - r["ref_entropy"]) < 1e-5, (rank, case, r)
            assert abs(r["accuracy"] - r["ref_accuracy"]) < 1e-6, (rank, case, r)
            assert r["loss_same"], (rank, case, r)
            assert 0 < r["ref_accuracy"] < 1, (rank, case, r)
