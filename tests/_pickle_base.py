# SPDX-License-Identifier: AGPL-3.0-only
import torch.nn as nn


class PickleBaseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(8)
        self.lin = nn.Linear(8, 8)

    def _impl(self, x):
        return self.lin(self.norm(x))

    def forward(self, x):
        return self._impl(x)
