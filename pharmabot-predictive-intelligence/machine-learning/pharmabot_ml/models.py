"""Neural networks. All prognosis models share the same input and output contract:

input   (batch, WINDOW, N_FEATURES) normalised channels plus component ages
output  rul (batch, components) in units of RUL_CAP_H, risk_logit (batch, components)
"""

from __future__ import annotations

import torch
from pharmabot_sim.spec import N_CHANNELS, N_COMPONENTS, WINDOW
from torch import Tensor, nn

from .dataset import N_FEATURES


class Head(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, 96), nn.GELU(), nn.Dropout(0.1))
        self.rul = nn.Linear(96, N_COMPONENTS)
        self.risk = nn.Linear(96, N_COMPONENTS)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor]:
        z = self.body(z)
        return self.rul(z), self.risk(z)


def window_summary(x: Tensor) -> Tensor:
    """Level, spread and trend of the window; a denoised shortcut next to the learned state."""
    half = WINDOW // 2
    trend = x[:, half:].mean(1) - x[:, :half].mean(1)
    spread = (x - x.mean(1, keepdim=True)).pow(2).mean(1).add(1e-6).sqrt()
    return torch.cat([x.mean(1), spread, trend], -1)


class LSTMPrognosis(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(N_FEATURES, hidden, batch_first=True)
        self.head = Head(hidden + 3 * N_FEATURES)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        out, _ = self.lstm(x)
        return self.head(torch.cat([out[:, -1], window_summary(x)], -1))


class TransformerPrognosis(nn.Module):
    """Patch-based encoder: 6-hour patches keep attention cheap and average out noise."""

    PATCH = 6

    def __init__(self, dim: int = 64, layers: int = 2, heads: int = 4):
        super().__init__()
        self.embed = nn.Linear(N_FEATURES * self.PATCH, dim)
        self.position = nn.Parameter(torch.zeros(1, WINDOW // self.PATCH, dim))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 2, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = Head(dim + 3 * N_FEATURES)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        patches = x.reshape(-1, WINDOW // self.PATCH, N_FEATURES * self.PATCH)
        z = self.encoder(self.embed(patches) + self.position)
        return self.head(torch.cat([z.mean(1), window_summary(x)], -1))


class Autoencoder(nn.Module):
    """Rebuilds how the last hours differ from the robot's own recent baseline.

    Slow wear moves the baseline and is ignored; a sudden change the bottleneck cannot
    rebuild is unusual. The baseline level is a side input because normal swings depend on it.
    """

    HOURS = 6

    def __init__(self, latent: int = 12):
        super().__init__()
        n = N_CHANNELS * self.HOURS
        self.encoder = nn.Sequential(
            nn.Linear(n + N_CHANNELS, 128), nn.GELU(), nn.Linear(128, latent)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent + N_CHANNELS, 128), nn.GELU(), nn.Linear(128, n)
        )

    def forward(self, x: Tensor) -> Tensor:
        """(batch, WINDOW, channels) -> mean squared residual per channel (batch, channels)."""
        baseline = x[:, : -self.HOURS].mean(1)
        change = x[:, -self.HOURS :] - baseline.unsqueeze(1)
        flat = change.reshape(-1, N_CHANNELS * self.HOURS)
        code = self.encoder(torch.cat([flat, baseline], -1))
        rebuilt = self.decoder(torch.cat([code, baseline], -1))
        return (rebuilt - flat).reshape(-1, self.HOURS, N_CHANNELS).pow(2).mean(1)


PROGNOSIS_MODELS = {
    "lstm": LSTMPrognosis,
    "lstm_physics": LSTMPrognosis,  # same network, trained with the physics loss
    "transformer": TransformerPrognosis,
}
