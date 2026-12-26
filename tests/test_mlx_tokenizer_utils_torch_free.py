# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import subprocess
import sys
import textwrap


def test_tokenizer_utils_imports_and_patches_without_torch():
    # Subprocess: init the package, then block torch and re-exec only tokenizer_utils.
    script = textwrap.dedent(
        """
        import importlib, importlib.abc, importlib.machinery, sys
        import unsloth_zoo.tokenizer_utils  # init package (torch may be present)

        class _FailLoader(importlib.abc.Loader):
            def create_module(self, spec): return None
            def exec_module(self, module): raise ImportError("torch blocked")

        class _Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "torch" or name.startswith("torch."):
                    return importlib.machinery.ModuleSpec(name, _FailLoader())
                return None

        sys.meta_path.insert(0, _Block())
        for m in [k for k in list(sys.modules) if k == "torch" or k.startswith("torch.")]:
            del sys.modules[m]
        del sys.modules["unsloth_zoo.tokenizer_utils"]

        import unsloth_zoo.tokenizer_utils as tu
        assert tu.torch is None, tu.torch
        assert tu.patch_tokenizer(model=None, tokenizer=None) == (None, None)

        class FakeTok:
            pad_token = "<pad>"; pad_token_id = 0
            eos_token = "</s>"; eos_token_id = 1
            def __len__(self): return 32

        _, tok = tu.patch_tokenizer(model=None, tokenizer=FakeTok())
        assert tok is not None
        print("TORCH_FREE_OK")
        """
    )
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert "TORCH_FREE_OK" in r.stdout, f"stdout={r.stdout}\n---\nstderr={r.stderr}"
