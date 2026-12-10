"""Drone actions and the mapping from gesture classes to actions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Action(str, Enum):
    FORWARD = "forward"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"
    ROTATE_CW = "rotate_cw"
    ROTATE_CCW = "rotate_ccw"
    HOVER = "hover"
    TAKEOFF = "takeoff"
    LAND = "land"


# Default step for each action: centimetres for moves, degrees for rotations.
# T.S: 30 cm feels small in the big lab room, revisit after the first real flights
# (maybe 40?). Rotations at 45 look ok on video.
DEFAULT_AMOUNT = {
    Action.FORWARD: 30, Action.BACK: 30, Action.LEFT: 30, Action.RIGHT: 30,
    Action.UP: 30, Action.DOWN: 30, Action.ROTATE_CW: 45, Action.ROTATE_CCW: 45,
    Action.HOVER: 0, Action.TAKEOFF: 0, Action.LAND: 0,
}

# Tello SDK limits for move and rotate commands.
# (from the SDK doc, move is 20-500 cm and rotate is 1-360 degrees)
MOVE_LIMITS = (20, 500)
ROTATE_LIMITS = (1, 360)

MOVES = {Action.FORWARD, Action.BACK, Action.LEFT, Action.RIGHT, Action.UP, Action.DOWN}
ROTATIONS = {Action.ROTATE_CW, Action.ROTATE_CCW}


@dataclass(frozen=True)
class Command:
    action: Action
    amount: int = 0

    def __post_init__(self):
        if self.action in MOVES:
            lo, hi = MOVE_LIMITS
            if not lo <= self.amount <= hi:
                raise ValueError(f"{self.action.value}: distance must be {lo}-{hi} cm, got {self.amount}")
        elif self.action in ROTATIONS:
            lo, hi = ROTATE_LIMITS
            if not lo <= self.amount <= hi:
                raise ValueError(f"{self.action.value}: angle must be {lo}-{hi} degrees, got {self.amount}")

    def __str__(self) -> str:
        return f"{self.action.value} {self.amount}" if self.amount else self.action.value


def _norm(label: str) -> str:
    return " ".join(label.strip().lower().split())


class GestureMap:
    """Maps gesture class names (as trained by students) to commands.

    Class names are matched case-insensitively and ignoring extra spaces,
    because students type them by hand in Teachable Machine.
    Upper/lower case does not matter when matching the names.

    T.S: Greek class names work too (tested "Γροθιά"), but accents are NOT
    ignored, so "Γροθια" != "Γροθιά". Revisit, kids will forget the accent.
    """

    def __init__(self):
        self._map: dict[str, Command] = {}

    def set(self, label: str, action: Action | str, amount: int | None = None) -> "GestureMap":
        action = Action(action)
        if amount is None:
            amount = DEFAULT_AMOUNT[action]
        self._map[_norm(label)] = Command(action, amount)
        return self

    def get(self, label: str) -> Command | None:
        return self._map.get(_norm(label))

    def labels(self) -> list[str]:
        return list(self._map)

    # T.S: parse() is only for the command line, from python code use set()
    @classmethod
    def parse(cls, spec: str) -> "GestureMap":
        """Parse 'Fist=forward:30, Palm=back, Thumb up=up:20'."""
        gm = cls()
        for item in filter(None, (s.strip() for s in spec.split(","))):
            label, _, rhs = item.partition("=")
            if not rhs:
                raise ValueError(f"Bad mapping '{item}', expected label=action[:amount]")
            action, _, amount = rhs.strip().partition(":")
            gm.set(label, action.strip(), int(amount) if amount else None)
        return gm
