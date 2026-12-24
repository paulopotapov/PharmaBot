"""From a stream of raw readings to one contract message per operating hour.

An adapter only translates: it calls `reading()` with a channel of the contract and a value in the
contract's unit. It never sends anything back to the robot. This package has no code that moves,
stops or configures a physical machine.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from pharmabot_sim.spec import CHANNEL_KEYS, COMPONENT_KEYS, CONTRACT_VERSION

from .contract import PREFIX, Telemetry

log = logging.getLogger("adapter")
HOUR_S = 3600.0
# how the readings of an hour become one number; everything else is averaged
TOTALS = {"distance_km", "ctrl_faults_ph"}
PEAKS = {"caster_impact_g"}


@dataclass
class PartLog:
    """Operating hour at which every part was installed. It lives in a file next to the adapter,
    because robots rarely know the age of their own parts."""

    file: Path
    hour: int = 0
    installed: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COMPONENT_KEYS, 0))

    @classmethod
    def open(cls, file: Path) -> PartLog:
        if not file.exists():
            return cls(file)
        data = json.loads(file.read_text())
        return cls(file, data["hour"], {k: data["installed"].get(k, 0) for k in COMPONENT_KEYS})

    def save(self) -> None:
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"hour": self.hour, "installed": self.installed}, indent=1))
        tmp.replace(self.file)

    def replaced(self, component: str) -> float:
        """Call when a technician swaps a part. Returns the age the old one reached."""
        age = self.hour - self.installed[component]
        self.installed[component] = self.hour
        self.save()
        return float(age)


class HourlyAggregator:
    def __init__(self, robot: str, parts: PartLog):
        self.robot, self.parts = robot, parts
        self.start: datetime | None = None
        self.in_service = True
        self._sum: dict[str, float] = {}
        self._count: dict[str, int] = {}

    def reading(self, channel: str, value: float | None) -> None:
        if channel not in CHANNEL_KEYS:
            raise KeyError(channel)
        if value is None or not math.isfinite(value):
            return  # not measured, stays missing
        old = self._sum.get(channel)
        if channel in PEAKS:
            self._sum[channel] = value if old is None else max(old, value)
        else:
            self._sum[channel] = value + (old or 0.0)
        self._count[channel] = self._count.get(channel, 0) + 1

    def flush(self, now: datetime | None = None) -> Telemetry | None:
        """The finished hour, or None while it is still running or nothing was measured."""
        now = now or datetime.now(UTC)
        if self.start is None:
            self.start = now
        if (now - self.start).total_seconds() < HOUR_S:
            return None
        self.start = now
        self.parts.hour += 1
        self.parts.save()
        whole = TOTALS | PEAKS
        channels = {
            k: round(v if k in whole else v / self._count[k], 4) for k, v in self._sum.items()
        }
        self._sum, self._count = {}, {}
        if not channels:
            return None
        ages = {k: float(self.parts.hour - self.parts.installed[k]) for k in COMPONENT_KEYS}
        return Telemetry(
            v=CONTRACT_VERSION,
            robot=self.robot,
            ts=now,
            hour=self.parts.hour,
            in_service=self.in_service,
            channels=channels,
            age_h=ages,
        )


def topic(robot: str) -> str:
    return f"{PREFIX}/{robot}/telemetry"


def payload(message: Telemetry) -> str:
    """JSON without the channels that were not measured."""
    body = message.model_dump(mode="json")
    body["channels"] = {k: v for k, v in body["channels"].items() if v is not None}
    return json.dumps(body)
