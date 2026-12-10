"""Safety envelope: every command is checked against a virtual box before it flies.

The Tello has no absolute positioning, so the pose is estimated by dead
reckoning from the commands that were actually executed, and the height is
corrected from the drone's own height sensor when it is available. The
envelope is deliberately conservative: it is a classroom safety net, not a
navigation system.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .commands import Action, Command

TAKEOFF_HEIGHT_CM = 80  # approximate hover height of the Tello after takeoff
# T.S: 80 is from memory, measure it on our Tello with the tof sensor (I think 70-90).
# It is corrected anyway after the first command from the measured heigth.


@dataclass
class Pose:
    x: float = 0.0     # cm, forward from the takeoff point at takeoff heading
    y: float = 0.0     # cm, to the right
    z: float = 0.0     # cm, height above the floor
    yaw: float = 0.0   # degrees, clockwise from the takeoff heading
    airborne: bool = False


@dataclass
class Verdict:
    allowed: bool
    reason: str


class SafetyEnvelope:
    """Keeps the drone inside a box around the takeoff point.

    half_width_cm   allowed distance from the takeoff point in x and y
    max_height_cm   ceiling
    min_height_cm   floor for DOWN commands while airborne (landing is separate)
    min_battery     below this percentage only LAND is allowed
    """

    # T.S: the lab ceiling is ~3 m, 180 is conservative on purpose. For schools
    # with low ceilings the teacher should lower it. Revisit the default.
    def __init__(self, half_width_cm: float = 200, max_height_cm: float = 180,
                 min_height_cm: float = 30, min_battery: int = 20):
        self.half_width_cm = half_width_cm
        self.max_height_cm = max_height_cm
        self.min_height_cm = min_height_cm
        self.min_battery = min_battery
        self.pose = Pose()

    def _displacement(self, cmd: Command) -> tuple[float, float, float]:
        a, d = cmd.action, cmd.amount
        rad = math.radians(self.pose.yaw)
        fwd = (math.cos(rad), math.sin(rad))
        right = (-math.sin(rad), math.cos(rad))
        if a == Action.FORWARD:
            return d * fwd[0], d * fwd[1], 0
        if a == Action.BACK:
            return -d * fwd[0], -d * fwd[1], 0
        if a == Action.RIGHT:
            return d * right[0], d * right[1], 0
        if a == Action.LEFT:
            return -d * right[0], -d * right[1], 0
        if a == Action.UP:
            return 0, 0, d
        if a == Action.DOWN:
            return 0, 0, -d
        return 0, 0, 0

    def check(self, cmd: Command, battery: int | None = None) -> Verdict:
        a = cmd.action
        if a == Action.LAND:
            return Verdict(self.pose.airborne, "ok" if self.pose.airborne else "not_airborne")
        if battery is not None and battery < self.min_battery:
            return Verdict(False, f"battery_below_{self.min_battery}")
        if a == Action.TAKEOFF:
            return Verdict(not self.pose.airborne, "ok" if not self.pose.airborne else "already_airborne")
        if not self.pose.airborne:
            return Verdict(False, "not_airborne")
        if a in (Action.HOVER, Action.ROTATE_CW, Action.ROTATE_CCW):
            # rotating in place never leaves the box, so always ok
            return Verdict(True, "ok")
        dx, dy, dz = self._displacement(cmd)
        x, y, z = self.pose.x + dx, self.pose.y + dy, self.pose.z + dz
        if abs(x) > self.half_width_cm or abs(y) > self.half_width_cm:
            return Verdict(False, "outside_horizontal_box")
        if z > self.max_height_cm:
            return Verdict(False, "above_ceiling")
        if z < self.min_height_cm:
            return Verdict(False, "below_floor")
        return Verdict(True, "ok")

    def apply(self, cmd: Command, measured_height: float | None = None) -> None:
        """Update the estimated pose after a command has been executed."""
        # dead reckoning: we trust the command, not a sensor (only height has a sensor)
        # T.S: x/y drift a lot on the real drone (VPS on shiny floor), revisit.
        #      Maybe shrink the box a bit every N commands?
        a = cmd.action
        if a == Action.TAKEOFF:
            self.pose = Pose(z=TAKEOFF_HEIGHT_CM, airborne=True)
        elif a == Action.LAND:
            self.pose.z, self.pose.airborne = 0.0, False
        elif a == Action.ROTATE_CW:
            self.pose.yaw = (self.pose.yaw + cmd.amount) % 360
        elif a == Action.ROTATE_CCW:
            self.pose.yaw = (self.pose.yaw - cmd.amount) % 360
        else:
            dx, dy, dz = self._displacement(cmd)
            self.pose.x += dx
            self.pose.y += dy
            self.pose.z += dz
        if measured_height is not None and self.pose.airborne and measured_height > 0:
            self.pose.z = float(measured_height)
