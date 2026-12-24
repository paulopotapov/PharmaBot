"""Neural networks. All prognosis models share the same input and output contract:

input   (batch, WINDOW, N_FEATURES) from pharmabot_features
output  rul (batch, components) in units of RUL_CAP_H, risk_logit (batch, components)
"""

from __future__ import annotations

import math

import torch
from pharmabot_sim.spec import N_CHANNELS, N_COMPONENTS, RISK_HORIZON_H, RUL_CAP_H, WINDOW
from torch import Tensor, nn

from .dataset import N_FEATURES

HORIZON = math.log(RISK_HORIZON_H / RUL_CAP_H)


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


class GRUPrognosis(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(N_FEATURES, hidden, batch_first=True)
        self.head = Head(hidden + 3 * N_FEATURES)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        out, _ = self.gru(x)
        return self.head(torch.cat([out[:, -1], window_summary(x)], -1))


class CausalBlock(nn.Module):
    def __init__(self, dim: int, dilation: int):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(dim, dim, 3, dilation=dilation)
        self.mix = nn.Conv1d(dim, dim, 1)
        self.drop = nn.Dropout(0.1)

    def forward(self, x: Tensor) -> Tensor:
        z = nn.functional.gelu(self.conv(nn.functional.pad(x, (self.pad, 0))))
        return x + self.drop(self.mix(z))


class TCNPrognosis(nn.Module):
    """Dilated causal convolutions; the last output sees 61 hours, more than the window."""

    def __init__(self, dim: int = 48):
        super().__init__()
        self.enter = nn.Conv1d(N_FEATURES, dim, 1)
        self.blocks = nn.Sequential(*[CausalBlock(dim, 2**i) for i in range(5)])
        self.head = Head(dim + 3 * N_FEATURES)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        z = self.blocks(self.enter(x.transpose(1, 2)))
        return self.head(torch.cat([z[:, :, -1], window_summary(x)], -1))


class SurvivalPrognosis(nn.Module):
    """Predicts a Weibull distribution of the remaining life instead of a point.

    It learns from parts that were replaced before they failed (their life is a lower bound).
    Remaining life is the median, risk the probability mass inside the horizon, so the two can
    never contradict each other.
    """

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(N_FEATURES, hidden, batch_first=True)
        self.head = Head(hidden + 3 * N_FEATURES)

    def parameters_of(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """log scale (in units of the cap) and shape"""
        out, _ = self.gru(x)
        a, b = self.head(torch.cat([out[:, -1], window_summary(x)], -1))
        return a.clamp(-6.0, 4.0), 0.5 + 7.5 * torch.sigmoid(b)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        log_scale, shape = self.parameters_of(x)
        median = torch.exp(log_scale + math.log(math.log(2)) / shape)
        hazard = torch.exp(shape * (HORIZON - log_scale)).clamp(1e-6, 30.0)
        # logit of 1 - exp(-hazard)
        return median, torch.log(torch.expm1(hazard))


def survival_loss(log_scale: Tensor, shape: Tensor, y: Tensor, failed: Tensor) -> Tensor:
    """Negative log-likelihood; lives that did not end in a failure only say "at least y"."""
    t = torch.log(y.clamp(min=0.5 / RUL_CAP_H))
    z = (shape * (t - log_scale)).clamp(max=12)
    log_density = torch.log(shape) + z - t
    return torch.exp(z) - failed * log_density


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

    def __init__(self, latent: int = 16):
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
    "gru": GRUPrognosis,
    "tcn": TCNPrognosis,
    "transformer": TransformerPrognosis,
    "survival": SurvivalPrognosis,
}
