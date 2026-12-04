"""Shared Pydantic domain contracts for game state, commands, threats, and calibration."""
from time import time
from typing import Literal
from pydantic import BaseModel, Field


class Position(BaseModel):
    """Normalized [0..1] arena target coordinates and zone label."""

    zone: str
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class Command(BaseModel):
    """Parsed card deployment action queued for execution."""

    command_id: str
    action: Literal["deploy", "next"] = "deploy"
    card: str
    position: Position
    confidence: float = Field(default=1.0, ge=0, le=1)
    original_text: str
    timestamp: float = Field(default_factory=time)


class HandCard(BaseModel):
    """Single recognized hand slot with elixir cost and vision confidence."""

    slot: int
    card: str | None
    cost: int | None
    confidence: float = Field(ge=0, le=1)


class EnemyThreat(BaseModel):
    """Detected enemy unit badge mapped onto the A1-H6 grid and lane."""

    zone: str
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(default=0.10, ge=0.02, le=0.5)
    h: float = Field(default=0.11, ge=0.02, le=0.5)
    lane: Literal["left", "right", "center"]
    severity: Literal["high", "medium", "low"] = "medium"


class GameState(BaseModel):
    """Unified match telemetry published by mock or hardware vision."""

    timestamp: float
    match_active: bool
    connected: bool
    simulated: bool = False
    elixir: float = Field(ge=0, le=10)
    elixir_confidence: float = Field(ge=0, le=1)
    hand: list[HandCard] = Field(min_length=4, max_length=4)
    screen_width: int
    screen_height: int
    enemy_left_destroyed: bool = False
    enemy_right_destroyed: bool = False
    enemy_threats: list[EnemyThreat] = Field(default_factory=list)


class ExecutionResult(BaseModel):
    """Recorded deployment lifecycle outcome and end-to-end latency."""

    command_id: str
    status: Literal[
        "simulated",
        "success",
        "rejected",
        "cancelled",
        "input_sent",
        "unconfirmed",
        "failed",
    ]
    card: str
    slot: int | None = None
    execution_latency_ms: float | None = None
    total_latency_ms: float
    message: str


class CalibrationConfig(BaseModel):
    """Normalized arena, four card slots, elixir region, and HSV thresholds."""

    arena: list[float] = Field(min_length=4, max_length=4)
    slots: list[list[float]] = Field(min_length=4, max_length=4)
    elixir: list[float] = Field(min_length=4, max_length=4)
    card_threshold: float = Field(default=0.88, ge=0, le=1)
    elixir_hsv: list[list[int]] = Field(
        default=[[125, 90, 90], [179, 255, 255]], min_length=2, max_length=2
    )
