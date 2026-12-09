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

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SCRIPT = textwrap.dedent(
    """
    import json, os, sys, threading, types
    os.environ.pop("TORCH_COMPILE_CACHE_KEY_TAG", None)
    import torch
    import unsloth_zoo.gguf_kernels.ops as ops
    assert ops.__file__.startswith(sys.argv[1]), ops.__file__
    config = torch.compiler.config
    if not hasattr(config, "cache_key_tag"):
        print(json.dumps({"skip": True}))
        raise SystemExit(0)
    config.cache_key_tag = ""
    from unsloth_zoo.torch_config import publish_torch_config
    publish_torch_config(config, "cache_key_tag")
    # A stand-in kernel file so the tag is computed without Triton.
    ops._tk = types.SimpleNamespace(__file__ = ops.__file__)
    ops._tag_compile_caches()
    # Read before any other tagger runs: a later tagger re-publishes the whole tag string and would hide a miss here.
    first = []
    thread = threading.Thread(target = lambda: first.append(config.cache_key_tag))
    thread.start()
    thread.join()
    first_env = os.environ.get("TORCH_COMPILE_CACHE_KEY_TAG")
    from unsloth_zoo.inductor_nonowning_inplace import NONOWNING_INPLACE_CACHE_TAG, _tag_inductor_cache
    from unsloth_zoo.torch_config import set_torch_config
    set_torch_config(config, "cache_key_tag", "")
    for _ in range(2):
        _tag_inductor_cache()
        ops._tag_compile_caches()
    tags = config.cache_key_tag.split(",")
    assert len(tags) == len(set(tags)) and NONOWNING_INPLACE_CACHE_TAG in tags, config.cache_key_tag
    seen = []
    thread = threading.Thread(target = lambda: seen.append(config.cache_key_tag))
    thread.start()
    thread.join()
    print(json.dumps({
        "main": config.cache_key_tag,
        "thread": seen[0],
        "env": os.environ.get("TORCH_COMPILE_CACHE_KEY_TAG"),
        "first_thread": first[0],
        "first_env": first_env,
    }))
    """
)


def test_gguf_cache_tag_reaches_other_threads_and_workers():
    env = dict(os.environ, PYTHONPATH = _ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), UNSLOTH_IS_PRESENT = "1")
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT, os.path.join(_ROOT, "unsloth_zoo")],
        env = env, capture_output = True, text = True, timeout = 600,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    result = json.loads(out.stdout.strip().splitlines()[-1])
    if result.get("skip"):
        pytest.skip(reason = "torch < 2.6 has no torch.compiler.config.cache_key_tag to tag")
    assert "unsloth_zoo_gguf:" in result["main"]
    assert result["thread"] == result["main"]
    assert result["env"] == result["main"]
    # The GGUF tagger alone must reach other threads and compile workers.
    assert "unsloth_zoo_gguf:" in result["first_thread"], result
    assert "unsloth_zoo_gguf:" in (result["first_env"] or ""), result
