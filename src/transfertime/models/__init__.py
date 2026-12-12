import torch
from torch import nn
import torch.nn.functional as F
from ..data import L, H


class Project(nn.Module):
    def forward(self, x):
        return self.head(self.encode(x))

    def heads(self):
        return [self.head]


class LSTM(Project):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(1, 32, batch_first=True)
        self.head = nn.Linear(32, H)

    def encode(self, x):
        return self.rnn(x.unsqueeze(-1))[0][:, -1]


class TCN(Project):
    """Evaluate only ancestors of the final output of a dilated TCN."""

    receptive = 1 + 2 * sum(2**j for j in range(6))

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(3 if j == 0 else 96, 32) for j in range(6)
        )
        self.head = nn.Linear(32, H)

    def sequence(self, x, dense=False):
        z = x.unsqueeze(-1)
        for j, layer in enumerate(self.layers):
            if dense:
                d = 2**j
                u = F.pad(z, (0, 0, 2 * d, 0))
                taps = torch.cat([u[:, i : i + z.size(1)] for i in (0, d, 2 * d)], -1)
            else:
                # Stride two, aligned to the right edge. Same taps as dilation 2**j.
                u = F.pad(z, (0, 0, 1 + z.size(1) % 2, 0))
                taps = u.unfold(1, 3, 2).transpose(-1, -2).flatten(2)
                z = u[:, 2::2]
            z = F.relu(layer(taps) + z)
        return z

    def encode(self, x):
        return self.sequence(x)[:, -1]


class NBEATS(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(L, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            for _ in range(3)
        )
        self.back = nn.ModuleList(nn.Linear(64, L) for _ in range(2))
        self.out = nn.ModuleList(nn.Linear(64, H) for _ in range(3))

    def heads(self):
        return self.out

    def encode(self, x):
        feats = []
        for j, b in enumerate(self.blocks):
            z = b(x)
            feats.append(z)
            if j < 2:
                x = x - self.back[j](z)
        return torch.cat(feats, 1)

    def components(self, x):
        return torch.stack([f(z) for f, z in zip(self.out, self.encode(x).chunk(3, 1))])

    def forward(self, x):
        return self.components(x).sum(0)


class DLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.trend = nn.Linear(L, H)
        self.rest = nn.Linear(L, H)

    def encode(self, x):
        m = F.avg_pool1d(F.pad(x[:, None], (12, 12), mode="replicate"), 25, 1).squeeze(
            1
        )
        return m, x - m

    def forward(self, x):
        m, r = self.encode(x)
        return self.trend(m) + self.rest(r)


models = {m.__name__: m for m in [TCN, LSTM, NBEATS, DLinear]}


def mmd(x, y, sigma):
    k = torch.exp(
        -torch.cdist(torch.cat((x, y)), torch.cat((x, y))).square() / (2 * sigma**2)
    )
    n = len(x)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()
