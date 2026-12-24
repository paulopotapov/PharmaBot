"""Robots with a vendor interface of their own: a mapping file instead of code.

Reeman and similar vendors give their field names only with the robot or its SDK. Guessing them
would produce an adapter that looks finished and is wrong, so this one starts from a file that
somebody fills in with the vendor's documentation at hand (`contract/mapping.example.json`):

    {"battery_soc": {"field": "<path in the vendor's message>", "scale": 1, "offset": 0}}

Channels without an entry, or with an empty field, stay missing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pharmabot_sim.spec import CHANNEL_KEYS

from .base import HourlyAggregator


@dataclass(frozen=True)
class Source:
    field: str
    scale: float = 1.0
    offset: float = 0.0


def load(file: Path) -> dict[str, Source]:
    data = json.loads(file.read_text())
    unknown = set(data) - set(CHANNEL_KEYS)
    if unknown:
        raise ValueError(f"not a channel of the contract: {', '.join(sorted(unknown))}")
    return {k: Source(**v) for k, v in data.items() if v["field"]}


def find(message: dict, path: str) -> float | None:
    """Follows a dotted path; anything that is not a number counts as not measured."""
    value: object = message
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def translate(message: dict, mapping: dict[str, Source], out: HourlyAggregator) -> None:
    for channel, source in mapping.items():
        value = find(message, source.field)
        out.reading(channel, None if value is None else value * source.scale + source.offset)
