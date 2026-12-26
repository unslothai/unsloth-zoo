# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ast
import os

_LOADER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth_zoo", "mlx", "loader.py")


def _warn():
    # loader.py imports mlx, so lift the helper out.
    src = open(_LOADER, encoding = "utf-8").read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_warn_block_swap")
    ns = {}
    exec(compile(ast.Module(body = [fn], type_ignores = []), _LOADER, "exec"), ns)
    return ns["_warn_block_swap"]


def test_mlx_drops_offload_layers_and_its_old_name(capsys):
    warn = _warn()
    for kwargs in ({"offload_layers": 4}, {"block_swap_layers": "auto"}, {"offload_layers": 4, "block_swap_layers": 2}):
        warn(kwargs)
        assert kwargs == {}
        assert "offload_layers has no effect on Apple Silicon" in capsys.readouterr().out
    kwargs = {"max_seq_length": 2048}
    warn(kwargs)
    assert kwargs == {"max_seq_length": 2048} and capsys.readouterr().out == ""
