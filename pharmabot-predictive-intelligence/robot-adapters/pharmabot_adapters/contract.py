"""The messages a robot, or an adapter in front of it, publishes over MQTT.

One telemetry message summarises one operating hour. Channels a robot cannot measure are left
out: they count as missing, the models were trained with missing readings, and the interface
says how much of the data behind an estimate was real.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pharmabot_sim.spec import CHANNEL_KEYS, COMPONENT_KEYS, CONTRACT_VERSION
from pydantic import AwareDatetime, BaseModel, Field, field_validator

RobotId = Annotated[str, Field(pattern=r"^[A-Z]{2,8}-\d{2,6}$")]
Finite = Annotated[float, Field(allow_inf_nan=False, ge=-1e6, le=1e6)]
Hours = Annotated[float, Field(allow_inf_nan=False, ge=0, le=1e6)]
PREFIX = "pharmabot/v1"


class Telemetry(BaseModel):
    v: Literal[CONTRACT_VERSION]  # type: ignore[valid-type]
    robot: RobotId
    ts: AwareDatetime
    hour: int = Field(ge=0, le=10**7, description="Operating hours since commissioning")
    in_service: bool = Field(description="False while the robot is stopped for repair")
    channels: dict[str, Finite | None] = Field(
        description="Hourly averages by channel name; leave out what is not measured"
    )
    age_h: dict[Literal[COMPONENT_KEYS], Hours] = Field(  # type: ignore[valid-type]
        description="Hours since each part was installed"
    )

    @field_validator("channels", mode="before")
    @classmethod
    def unusable_is_missing(cls, value: object) -> object:
        """One broken sensor must not cost the other readings of the message."""
        if not isinstance(value, dict):
            return value
        if not set(value) & set(CHANNEL_KEYS):
            raise ValueError("no known channel")
        return {k: _number(value.get(k)) for k in CHANNEL_KEYS}

    @field_validator("age_h")
    @classmethod
    def every_part(cls, value: dict) -> dict:
        if set(value) != set(COMPONENT_KEYS):
            raise ValueError("the age of every part is needed")
        return value


def _number(x: object) -> float | None:
    if isinstance(x, bool) or not isinstance(x, int | float):
        return None
    return float(x) if math.isfinite(x) and abs(x) <= 1e6 else None


class Event(BaseModel):
    robot: RobotId
    ts: AwareDatetime
    kind: Literal["failed", "replaced"]
    component: Literal[COMPONENT_KEYS]  # type: ignore[valid-type]
    age_h: Hours


def schemas() -> dict:
    return {"telemetry": Telemetry.model_json_schema(), "event": Event.model_json_schema()}


def main() -> None:
    """Writes the JSON schemas for people who implement a robot in another language."""
    folder = Path(__file__).resolve().parent.parent / "contract"
    for name, schema in schemas().items():
        (folder / f"{name}.schema.json").write_text(json.dumps(schema, indent=2) + "\n")


if __name__ == "__main__":
    main()
