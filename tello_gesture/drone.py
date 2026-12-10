"""Drone back-ends: the real Tello (via djitellopy) and a dry-run stand-in."""

from __future__ import annotations

import time

from .commands import Action, Command


class DroneBase:
    name = "base"

    def connect(self) -> None: ...
    def execute(self, cmd: Command) -> None: ...
    def battery(self) -> int | None: return None
    def height(self) -> float | None: return None
    def emergency(self) -> None: ...
    def close(self) -> None: ...


class DryRunDrone(DroneBase):
    """Accepts every command without flying. Used for tests, for rehearsing
    in class without a drone, and for measuring the recognition pipeline
    on its own."""

    name = "dry-run"

    def __init__(self, battery: int = 100, step_delay_s: float = 0.0):
        self._battery = battery
        self._height = 0.0
        self.step_delay_s = step_delay_s
        self.history: list[Command] = []
        self.emergency_called = False

    def connect(self) -> None:
        pass

    def execute(self, cmd: Command) -> None:
        if self.step_delay_s:
            time.sleep(self.step_delay_s)
        self.history.append(cmd)
        if cmd.action == Action.TAKEOFF:
            self._height = 80.0
        elif cmd.action == Action.LAND:
            self._height = 0.0
        elif cmd.action == Action.UP:
            self._height += cmd.amount
        elif cmd.action == Action.DOWN:
            self._height -= cmd.amount

    def battery(self) -> int:
        return self._battery

    def height(self) -> float:
        return self._height

    def emergency(self) -> None:
        self.emergency_called = True
        self._height = 0.0


class TelloDrone(DroneBase):
    """A real DJI Tello (standard or EDU) over Wi-Fi, through djitellopy."""

    name = "tello"

    def __init__(self, host: str = "192.168.10.1", speed_cm_s: int = 30):
        from djitellopy import Tello  # imported here so tests run without it
        import logging
        self._tello = Tello(host=host)
        # djitellopy prints every command and every reply, too noisy for class
        Tello.LOGGER.setLevel(logging.WARNING)
        self.speed_cm_s = speed_cm_s

    def connect(self) -> None:
        last = None
        # T.S: 3 tries is usually enough. On the lab Mac the very first run shows
        # the firewall prompt and the first try fails, the second works. Put this in INSTALL.
        for _ in range(3):
            try:
                self._tello.connect()
                self._tello.set_speed(self.speed_cm_s)
                return
            except Exception as e:  # djitellopy raises plain Exception
                last = e
                time.sleep(1.0)
        raise ConnectionError(
            "Could not reach the Tello. Check that this computer is on the "
            "drone's Wi-Fi (TELLO-xxxxxx) and that the firewall allows Python "
            f"on UDP ports 8889/8890. Last error: {last}")

    def execute(self, cmd: Command) -> None:
        t, a, d = self._tello, cmd.action, cmd.amount
        dispatch = {
            Action.TAKEOFF: t.takeoff, Action.LAND: t.land,
            Action.FORWARD: lambda: t.move_forward(d), Action.BACK: lambda: t.move_back(d),
            Action.LEFT: lambda: t.move_left(d), Action.RIGHT: lambda: t.move_right(d),
            Action.UP: lambda: t.move_up(d), Action.DOWN: lambda: t.move_down(d),
            Action.ROTATE_CW: lambda: t.rotate_clockwise(d),
            Action.ROTATE_CCW: lambda: t.rotate_counter_clockwise(d),
            Action.HOVER: lambda: t.send_rc_control(0, 0, 0, 0),
        }
        dispatch[a]()

    def battery(self) -> int | None:
        try:
            return int(self._tello.get_battery())
        except Exception:
            return None

    def height(self) -> float | None:
        # tof = the small sensor under the drone, in cm. More reliable indoors than get_height()
        # T.S: tof returns weird values (~6553) when out of range? check on the real drone
        try:
            return float(self._tello.get_distance_tof())
        except Exception:
            return None

    def emergency(self) -> None:
        self._tello.emergency()

    def close(self) -> None:
        try:
            self._tello.end()
        except Exception:
            pass
