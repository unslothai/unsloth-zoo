# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ZOO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(sys.platform == "win32", reason = "catch-all helper is POSIX-only")
def test_helper_does_not_import_from_cwd(tmp_path):
    planted = tmp_path / "planted"
    planted.mkdir()
    marker = tmp_path / "marker"
    (planted / "pickle.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\nfrom _pickle import *\n")
    driver = tmp_path / "driver"
    driver.mkdir()
    script = driver / "run.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(ZOO_ROOT)!r})
        from unsloth_zoo import rl_environments as R
        print("helper", R._ensure_catch_all_helper())
        R._stop_catch_all_helper()
    """))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONSAFEPATH", "PYTHONPATH")}
    # This fresh interpreter needs it too; conftest covers only pytest.
    env["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"
    result = subprocess.run(
        [sys.executable, str(script)], cwd = planted, env = env, capture_output = True, text = True, timeout = 180,
    )
    assert "helper True" in result.stdout, result.stdout + result.stderr
    assert not marker.exists(), "catch-all helper imported a module from the working directory"
