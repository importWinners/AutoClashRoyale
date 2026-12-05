"""Validated HTTP request schemas for AutoClashRoyale."""
from math import isfinite
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.models import Position
from backend.voice.parser import CARDS

ADB_SERIAL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
ADB_ADDRESS_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,118}(:[0-9]{1,5})?$")


def _require_finite(value: float, field_name: str = "coordinate") -> float:
    if not isfinite(value):
        raise ValueError(f"{field_name} must be a finite number.")
    return value


class StrictSchema(BaseModel):
    """Base schema rejecting unexpected payload fields."""

    model_config = ConfigDict(extra="forbid")


class Submission(StrictSchema):
    text: str = Field(min_length=1, max_length=500)
    pointer: Position | None = None


class PointerUpdate(StrictSchema):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    zone: str = Field(default="pointer", max_length=32)

    @field_validator("x", "y")
    @classmethod
    def check_finite_coords(cls, value: float) -> float:
        return _require_finite(value)


class TouchInput(StrictSchema):
    action: Literal["tap", "swipe"] = "tap"
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    x2: float | None = Field(default=None, ge=0, le=1)
    y2: float | None = Field(default=None, ge=0, le=1)
    duration_ms: int = Field(default=160, ge=40, le=1200)

    @field_validator("x", "y", "x2", "y2")
    @classmethod
    def check_finite_touch(cls, value: float | None) -> float | None:
        return _require_finite(value) if value is not None else None


class Microphone(StrictSchema):
    """Microphone selection and listening mode configuration."""

    device: str | int | None = None
    mode: Literal["continuous", "ptt"] = "continuous"
    active: bool = False

    @field_validator("device")
    @classmethod
    def check_device_bounds(cls, value: str | int | None) -> str | int | None:
        if isinstance(value, bool):
            raise ValueError("Invalid microphone device.")
        if isinstance(value, int) and not 0 <= value <= 256:
            raise ValueError("Microphone device index out of range.")
        if isinstance(value, str):
            cleaned = value.strip()
            if len(cleaned) > 128:
                raise ValueError("Microphone device name too long.")
            return cleaned or None
        return value


class PushToTalk(StrictSchema):
    active: bool = Field(strict=True)


class Simulation(StrictSchema):
    active: bool = True
    connected: bool = True
    elixir: float = Field(default=8, ge=0, le=10)
    enemy_left_destroyed: bool | None = None
    enemy_right_destroyed: bool | None = None

    @field_validator("elixir")
    @classmethod
    def check_finite_elixir(cls, value: float) -> float:
        return _require_finite(value, "elixir")


class TerritoryUpdate(StrictSchema):
    enemy_left_destroyed: bool | None = None
    enemy_right_destroyed: bool | None = None


class ThreatUpdate(StrictSchema):
    zones: list[str] = Field(default_factory=list, max_length=8)


class AutoCounterToggle(StrictSchema):
    enabled: bool


class ControllerConnect(StrictSchema):
    serial: str = Field(min_length=1, max_length=128)
    mode: Literal["Dry Run", "Live"] = "Dry Run"

    @field_validator("serial")
    @classmethod
    def check_safe_serial(cls, value: str) -> str:
        cleaned = value.strip()
        if not ADB_SERIAL_PATTERN.fullmatch(cleaned):
            raise ValueError("Invalid ADB device serial format.")
        return cleaned


class ModeChange(StrictSchema):
    mode: Literal["Simulation", "Dry Run", "Live"]


class TtsToggle(StrictSchema):
    enabled: bool


class NoiseFilterConfig(StrictSchema):
    noise_gate: bool = True
    require_wake_word: bool = False


class TeachReference(StrictSchema):
    frame: int = Field(ge=1)
    bounds: list[float] | None = Field(default=None, min_length=4, max_length=4)
    slot: int | None = Field(default=None, ge=1, le=4)
    card: str | None = None

    @field_validator("bounds")
    @classmethod
    def check_finite_bounds(cls, value: list[float] | None) -> list[float] | None:
        if value is not None:
            for item in value:
                _require_finite(item, "bounds")
        return value

    @field_validator("card")
    @classmethod
    def check_known_card(cls, value: str | None) -> str | None:
        if value is not None and value not in CARDS:
            raise ValueError("Unknown card specified.")
        return value


class SampleElixir(StrictSchema):
    frame: int = Field(ge=1)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)

    @field_validator("x", "y")
    @classmethod
    def check_finite_sample(cls, value: float) -> float:
        return _require_finite(value)


class AdbAddress(StrictSchema):
    address: str = Field(min_length=3, max_length=128)

    @field_validator("address")
    @classmethod
    def check_safe_address(cls, value: str) -> str:
        cleaned = value.strip()
        if not ADB_ADDRESS_PATTERN.fullmatch(cleaned):
            raise ValueError("Invalid wireless ADB host[:port] address.")
        if ":" in cleaned:
            port = int(cleaned.rsplit(":", 1)[1])
            if not 1 <= port <= 65535:
                raise ValueError("ADB TCP port must be between 1 and 65535.")
        return cleaned
