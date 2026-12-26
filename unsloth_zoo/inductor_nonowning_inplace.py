# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""torch < 2.16 may reuse a NonOwningLayout torch.cat input in place, silently giving wrong values."""

import __future__
import inspect
import os
import re
import textwrap

__all__ = ["patch_inductor_nonowning_inplace"]

NONOWNING_INPLACE_CACHE_TAG = "unsloth/inductor-nonowning-inplace"
_ANCHOR = "ir.MutationLayoutSHOULDREMOVE,"
_FLAG = "_unsloth_nonowning_inplace_guard"


def _torch_below_2_16():
    # 2.16 dev builds count: nightlies from before the fix still have the bug.
    import torch
    version = str(torch.__version__)
    found = re.match(r"(\d+)\.(\d+)", version)
    if found is None:
        return False
    major_minor = (int(found.group(1)), int(found.group(2)))
    return major_minor < (2, 16) or (major_minor == (2, 16) and ".dev" in version)


def _tag_inductor_cache():
    # The FX graph cache key does not hash this patch, so a warm cache would serve unpatched code.
    try:
        import torch.compiler.config as config
    except Exception:
        return
    current = getattr(config, "cache_key_tag", None)
    if not isinstance(current, str):
        return
    tags = [t for t in current.split(",") if t]
    if NONOWNING_INPLACE_CACHE_TAG not in tags:
        from unsloth_zoo.torch_config import set_torch_config
        set_torch_config(config, "cache_key_tag", ",".join(tags + [NONOWNING_INPLACE_CACHE_TAG]))
    # Inductor compile workers read the tag from the environment at startup.
    os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] = config.cache_key_tag


def _guard_subprocess_compiles():
    # Subprocess compile workers never run this patch but do take the parent's Inductor config.
    if "subprocess" not in os.environ.get("TORCHINDUCTOR_FX_COMPILE_MODE", "").lower():
        return
    import torch._inductor.config as inductor_config
    from unsloth_zoo.torch_config import set_torch_config
    set_torch_config(inductor_config, "inplace_buffers", False)


def _insert_nonowning(source):
    match = re.search(r"(?m)^([ \t]*)" + re.escape(_ANCHOR) + r"[ \t]*$", source)
    if match is None:
        return None
    return source[:match.end()] + "\n" + match.group(1) + "ir.NonOwningLayout," + source[match.end():]


def patch_inductor_nonowning_inplace():
    try:
        from torch._inductor import ir, scheduler
    except Exception:
        return False
    node = getattr(scheduler, "BaseSchedulerNode", None)
    original = getattr(node, "decide_inplace_update", None)
    if original is None or not hasattr(ir, "NonOwningLayout"):
        return False
    if getattr(original, _FLAG, False):
        # TORCHINDUCTOR_FX_COMPILE_MODE may be set after import, so a later call still guards it.
        _guard_subprocess_compiles()
        return True
    if os.environ.get("UNSLOTH_INDUCTOR_NONOWNING_GUARD", "1") == "0":
        return False
    if not _torch_below_2_16():
        return False
    try:
        source = textwrap.dedent(inspect.getsource(original))
    except (OSError, TypeError):
        return False
    # Already fixed (2.16, or a backport), or the tuple moved: leave it alone.
    if "NonOwningLayout" in source or source.count(_ANCHOR) != 1 or "super(" in source:
        return False
    source = _insert_nonowning(source)
    if source is None:
        return False
    namespace = {}
    flags = __future__.annotations.compiler_flag
    exec(compile(source, "<unsloth decide_inplace_update>", "exec", flags = flags, dont_inherit = True), scheduler.__dict__, namespace)
    patched = namespace["decide_inplace_update"]
    patched.__qualname__ = original.__qualname__
    patched.__doc__ = original.__doc__
    setattr(patched, _FLAG, True)
    patched._unsloth_original = original
    node.decide_inplace_update = patched
    _tag_inductor_cache()
    _guard_subprocess_compiles()
    return True


try:
    patch_inductor_nonowning_inplace()
except Exception as error:
    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        from unsloth_zoo.log import logger
        logger.warning(f"Unsloth: Could not apply the Inductor NonOwningLayout in-place guard: {error!r}")
