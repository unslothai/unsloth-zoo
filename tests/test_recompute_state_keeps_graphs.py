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

"""A layer traced before the first checkpoint recompute keeps its graph after it."""

import threading

import torch

from unsloth_zoo import gradient_checkpointing as GC


def _in_a_new_thread(check):
    """Every thread has a state of its own, so a new one has not run a recompute yet, whatever ran before."""
    result = []

    def run():
        try:
            result.append(check())
        except BaseException as error:
            result.append(error)

    thread = threading.Thread(target = run)
    thread.start()
    thread.join()
    if isinstance(result[0], BaseException):
        raise result[0]
    return result[0]


def test_the_graph_of_the_first_forward_is_used_after_a_recompute():
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()

    @torch.compile(backend = counter)
    def layer(x):
        return x * 2 if GC.in_gradient_checkpoint_recompute() else x + 1

    def check():
        x = torch.ones(3)
        assert torch.equal(layer(x), x + 1)
        with GC._gradient_checkpoint_recompute_marker():
            assert torch.equal(layer(x), x * 2)
        assert counter.frame_count == 2
        assert torch.equal(layer(x), x + 1)
        return counter.frame_count

    torch._dynamo.reset()
    try:
        assert _in_a_new_thread(check) == 2
    finally:
        torch._dynamo.reset()


def test_every_thread_starts_outside_a_recompute():
    def state():
        return GC._GC_RECOMPUTE_TLS.active, GC._GC_RECOMPUTE_TLS.function

    with GC._gradient_checkpoint_recompute_marker(len):
        assert state() == (True, len)
        assert _in_a_new_thread(state) == (False, None)
    assert state() == (False, None)
