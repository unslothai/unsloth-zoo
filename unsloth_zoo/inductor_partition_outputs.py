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

"""Inductor cuts a graph into pieces around ops that must stay outside a CUDA graph (Tag.cudagraph_unsafe). With
memory_planning (patch_torch_compile turns it on) MemoryPlanner gives a piece's results no lifetime past their last use inside that
piece, so results handed to the next piece shared one address and overwrote each other: 4-bit DoRA with block CUDA graphs
trained with a NaN loss. Only forward passes without gradients are planned, such as the first pass of a checkpointed block.
Here a piece's results count as outputs, as the whole graph's do. Graphs of one piece compile to the same code."""

import functools
import os

__all__ = ["patch_inductor_partition_outputs"]

PARTITION_OUTPUTS_CACHE_TAG = "unsloth/inductor-partition-outputs"
_FLAG = "_unsloth_partition_outputs"


def _output_names(signature):
    from torch._inductor import ir
    names = set()
    for node in signature.output_nodes:
        names.add(node.get_name())
        layout = getattr(node, "layout", None)
        if isinstance(layout, getattr(ir, "NonOwningLayout", ())):
            names.add(layout.view.get_name())  # a view: the buffer it reads
    return names


def _tag_inductor_cache():
    # The FX graph cache key does not see this patch: a warm cache would keep serving the wrong code.
    try:
        import torch.compiler.config as config
    except Exception:
        return
    current = getattr(config, "cache_key_tag", None)
    if not isinstance(current, str):
        return
    tags = [t for t in current.split(",") if t]
    if PARTITION_OUTPUTS_CACHE_TAG not in tags:
        from unsloth_zoo.torch_config import set_torch_config
        set_torch_config(config, "cache_key_tag", ",".join(tags + [PARTITION_OUTPUTS_CACHE_TAG]))
    # Inductor compile workers read the tag from the environment at startup.
    os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] = config.cache_key_tag


def _guard_subprocess_compiles():
    # TORCHINDUCTOR_FX_COMPILE_MODE=subprocess compiles in a worker without this patch, but with the parent's config.
    if "subprocess" not in os.environ.get("TORCHINDUCTOR_FX_COMPILE_MODE", "").lower():
        return
    import torch._inductor.config as inductor_config
    from unsloth_zoo.torch_config import set_torch_config
    set_torch_config(inductor_config, "memory_planning", False)


def patch_inductor_partition_outputs():
    """True when a piece's results keep their memory (patched now or before), False where torch does not cut graphs."""
    try:
        from torch._inductor.codegen import wrapper
        from torch._inductor.codegen.memory_planning import MemoryPlanner
    except Exception:
        return False
    original = getattr(MemoryPlanner, "compute_buffer_groups", None)
    if original is None or not hasattr(wrapper, "SubgraphPythonWrapperCodegen"):
        return False
    if not getattr(original, _FLAG, False):
        if "partition_signatures" not in wrapper.SubgraphPythonWrapperCodegen.__init__.__code__.co_varnames:
            return False

        @functools.wraps(original)
        def compute_buffer_groups(self, lines):
            name_to_group = original(self, lines)
            signature = getattr(self.wrapper, "partition_signatures", None)
            if signature is not None:
                outputs = _output_names(signature)
                for group in self.buffer_groups or ():
                    if not outputs.isdisjoint(group.names):
                        group.is_output = True
            return name_to_group

        setattr(compute_buffer_groups, _FLAG, True)
        compute_buffer_groups._unsloth_original = original
        MemoryPlanner.compute_buffer_groups = compute_buffer_groups
        _tag_inductor_cache()
    _guard_subprocess_compiles()
    return True


try:
    patch_inductor_partition_outputs()
except Exception as error:
    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        from unsloth_zoo.log import logger
        logger.warning(f"Unsloth: Could not keep the results of Inductor's graph pieces apart: {error!r}")
