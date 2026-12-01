# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import functools
import inspect
from importlib.util import find_spec

import triton
from packaging import version as package_version

from ._config import FLA_CACHE_RESULTS

TRITON_ABOVE_3_4_0 = package_version.parse(triton.__version__) >= package_version.parse("3.4.0")
TRITON_ABOVE_3_5_1 = package_version.parse(triton.__version__) >= package_version.parse("3.5.1")
# Unsloth: added for the fla PR #1000 num_stages relaxation in
# ops/gated_delta_rule/wy_fast.py.
TRITON_ABOVE_3_6_0 = package_version.parse(triton.__version__) >= package_version.parse("3.6.0")
# Unsloth: added for fla PR #983 (issue #640) backport in ops/common/chunk_o.py.
TRITON_ABOVE_3_7_1 = package_version.parse(triton.__version__) >= package_version.parse("3.7.1")
# Unsloth: for the fla PR #1399 backport in ops/common/chunk_o.py.
TRITON_ABOVE_3_8_0 = package_version.parse(triton.__version__) >= package_version.parse("3.8.0")

SUPPORTS_AUTOTUNE_CACHE = "cache_results" in inspect.signature(triton.autotune).parameters
autotune_cache_kwargs = {"cache_results": FLA_CACHE_RESULTS} if SUPPORTS_AUTOTUNE_CACHE else {}


# Unsloth: fla PR #1868 for plain triton.autotune kernels (see ops/utils/cache.py). Imported at bench
# time: fla.ops imports fla.utils.
def _restore_cuda_stack_bench(kernel_call, quantiles):
    from ..ops.utils.cache import restore_cuda_stack_bench
    return restore_cuda_stack_bench(kernel_call, quantiles)


_restore_cuda_stack_bench._unsloth_restores_cuda_stack = True
if "do_bench" in inspect.signature(triton.autotune).parameters:
    autotune_cache_kwargs["do_bench"] = _restore_cuda_stack_bench


# Unsloth: backported from fla PR #996. BaseBackend.is_available() runs on every dispatched
# call (the dispatch loop bypasses the cached can_use() to stay traceable), and an uncached
# find_spec of a missing package (flash_kda for every chunk_kda forward and backward) costs
# tens of microseconds of host time per call.
@functools.cache
def find_spec_cached(name):
    return find_spec(name)
