# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import random
import socket

# Below every OS's ephemeral range.
LOW, HIGH = 20000, 32000
SLICE = 1000


def _worker_index() -> int:
    worker = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
    return int(worker[2:]) if worker[2:].isdigit() else 0


def free_port() -> int:
    base = LOW + (_worker_index() * SLICE) % (HIGH - LOW)
    rng = random.Random()
    for _ in range(64):
        port = base + rng.randrange(SLICE)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
