"""One-pass action generation and set distillation for Robomimic Square."""

import torch
from torch import nn


class SquareStudent(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(23 + 28, width),
            nn.Mish(),
            nn.Linear(width, width),
            nn.Mish(),
            nn.Linear(width, 28),
            nn.Tanh(),
        )

    def forward(self, state, noise):
        actions = self.net(torch.cat((state, noise), dim=-1))
        return actions.unflatten(-1, (4, 7))


def chamfer_loss(student, teacher):
    """Match action-chunk samples in both directions within each observation."""
    distances = torch.cdist(student.flatten(-2), teacher.flatten(-2)).square()
    return distances.amin(dim=-1).mean() + distances.amin(dim=-2).mean()
