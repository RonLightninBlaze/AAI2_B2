"""Versioned small BrainNetCNN adaptation for fixed AAL-116 connectomes.

This is the project's declared E2E/E2N/N2G experiment, not a reproduction
of the published model. Signed connections and atlas ordering are preserved.
"""

import torch
from torch import nn


class EdgeToEdge(nn.Module):
    """Learn row/column weighted sums and broadcast their sum over edges."""

    def __init__(self, in_channels=1, out_channels=8, n_rois=116):
        super().__init__()
        self.row = nn.Conv2d(in_channels, out_channels, (1, n_rois), bias=True)
        self.column = nn.Conv2d(in_channels, out_channels, (n_rois, 1), bias=True)

    def forward(self, x):
        return self.row(x) + self.column(x)


class BrainNetCNN(nn.Module):
    """Map float32 [B,1,116,116] to raw [B,2] logits in TD/ASD order."""

    def __init__(self, dropout=0.30):
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        self.e2e = EdgeToEdge()
        self.e2n = nn.Conv2d(8, 8, (1, 116), bias=True)
        self.n2g = nn.Conv2d(8, 16, (116, 1), bias=True)
        self.activation = nn.LeakyReLU(0.1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(16, 2, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 116, 116):
            raise ValueError(f"Expected [B,1,116,116]; received {tuple(x.shape)}")
        if x.dtype != torch.float32:
            raise TypeError(f"Expected float32 connectivity; received {x.dtype}")
        x = self.activation(self.e2e(x))
        x = self.activation(self.e2n(x))
        x = self.activation(self.n2g(x))
        return self.classifier(self.dropout(x.flatten(1)))
