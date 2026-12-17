"""Shared policy + value network with a small residual head per player count."""
import torch
from torch import nn

MODES = (2, 3, 4)
NATIVE_FORMAT = "ceramic-09033bf7-v3"
FORMAT = NATIVE_FORMAT + "-refill"


def local_features(x):
    """Per-action descriptors, independent of absolute seat and factory labels."""
    counts = (4*x[:, :50]).reshape(-1, 10, 5, 1).round()
    occupied = (5*x[:, 89:114]).reshape(-1, 5, 5).sum(-1).round()
    row = torch.arange(6, device=x.device)
    free = row - nn.functional.pad(occupied, (1, 0))
    gap = free[:, None, None, :] - counts
    first = (torch.arange(10, device=x.device) == 0)[None, :, None, None] * x[:, 60, None, None, None]
    return torch.stack([counts.expand_as(gap), (-gap).relu(), (gap == 0) & (row > 0),
                        (row == 0).expand_as(gap), first.expand_as(gap)], dim=-1).flatten(1, 3)


def baseline(x, legal):
    # Fixed greedy reference. Never use any future tile information.
    weights = x.new_tensor([1., -2.5, 1.8, -1., -0.7])
    return (local_features(x) @ weights).masked_fill(~legal, -1.e9)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                    nn.SiLU(), nn.Linear(width, width))

    def forward(self, x):
        return x + self.layers(x)


class Agent(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.source = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 64))
        self.body = nn.Sequential(nn.Linear(230+64, width), *[Block(width) for _ in range(5)],
                                  nn.LayerNorm(width))
        self.context = nn.Linear(width, 96)
        self.source_policy = nn.Sequential(nn.Linear(64+96, 96), nn.SiLU(), nn.Linear(96, 30))
        self.value = nn.Linear(width, 4)
        self.mode = nn.Linear(width, 3*(30+4))
        # A soft greedy starting point. All parameters can change during self-play.
        self.prior = nn.Parameter(torch.tensor([.85, -2., 1.6, -1., -.6]))
        nn.init.zeros_(self.mode.weight)
        nn.init.zeros_(self.mode.bias)

    def forward(self, x, legal):
        return self.heads(x, legal)[:2]

    def heads(self, x, legal):
        supply = x[:, :50].reshape(-1, 10, 5)
        center = (torch.arange(10, device=x.device) == 0).float()[None, :, None]
        src = self.source(torch.cat([supply, center.expand(len(x), -1, -1)], -1))
        present = supply.sum(-1, keepdim=True) > 0
        summary = (src * present).sum(dim=1) / 5
        h = self.body(torch.cat([x[:, 50:], summary], dim=1))
        extra = (self.mode(h).reshape(-1, 3, 34) * x[:, 61:64, None]).sum(dim=1)
        ctx = self.context(h)[:, None, :].expand(-1, 10, -1)
        policy = self.source_policy(torch.cat([src, ctx], dim=2)) + extra[:, None, :30]
        policy = policy.flatten(1) + local_features(x) @ self.prior
        seats = x[:, 64:].reshape(-1, 4, 54)[:, :, 53]
        value = self.value(h) + extra[:, 30:]
        return policy.masked_fill(~legal, -1.e9), value.masked_fill(seats == 0, -1.e9), h
