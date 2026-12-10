"""The control loop: camera -> student's model -> stability filter -> safety -> drone."""

from __future__ import annotations

import time
from typing import Callable, Iterable, Iterator

import numpy as np

from .commands import Action, Command, GestureMap
from .drone import DroneBase
from .handgate import HandGate
from .logger import CsvLogger
from .safety import SafetyEnvelope
from .stability import StabilityFilter

KEY_ESC, KEY_TAKEOFF, KEY_LAND, KEY_QUIT = 27, ord("t"), ord("l"), ord("q")


def camera_frames(source: int | str = 0) -> Iterator[np.ndarray]:
    """Frames from a camera index or from a recorded video file.

    Replaying recorded videos lets the same gestures be run through the
    pipeline again with different filter settings, without flying."""
    import cv2

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Video source {source!r} could not be opened")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


class GestureController:
    """Runs one gesture-control session.

    Keyboard (when the preview window is shown): t take off, l land,
    q land and quit, ESC emergency motor stop.
    """

    def __init__(self, model, drone: DroneBase, gestures: GestureMap,
                 stability: StabilityFilter | None = None,
                 safety: SafetyEnvelope | None = None,
                 logger: CsvLogger | None = None,
                 gate: HandGate | None = None,
                 mirror: bool = True, show: bool = True,
                 battery_check_s: float = 5.0,
                 clock: Callable[[], float] = time.monotonic):
        self.model = model
        self.drone = drone
        self.gestures = gestures
        self.stability = stability or StabilityFilter()
        self.safety = safety or SafetyEnvelope()
        self.logger = logger
        self.gate = gate or HandGate()
        self._frame = None
        self.mirror = mirror
        self.show = show
        self.battery_check_s = battery_check_s
        self.clock = clock
        self.stopped_reason: str | None = None
        self._last_battery_check = float("-inf")
        self._battery: int | None = None

    # ---- commands -------------------------------------------------------

    def _state(self) -> dict:
        p = self.safety.pose
        return {"battery": self._battery, "est_x": p.x, "est_y": p.y,
                "est_z": p.z, "est_yaw": p.yaw, "drone": self.drone.name}

    def send(self, cmd: Command, onset: float | None = None, source: dict | None = None) -> bool:
        verdict = self.safety.check(cmd, self._battery)
        row = dict(source or {}, command=str(cmd), safety=verdict.reason, onset_time=onset)
        if self.logger:
            row["image"] = self.logger.save_image(self._frame)
        if not verdict.allowed:
            row.update(self._state(), time=self.clock())
            self._log(row, event=True)
            return False
        sent = self.clock()
        try:
            self.drone.execute(cmd)
        except Exception as e:  # the drone refused or timed out
            row.update(self._state(), time=self.clock(), safety=f"drone_error: {e}")
            self._log(row, event=True)
            return False
        done = self.clock()
        height = self.drone.height()
        self.safety.apply(cmd, measured_height=height)
        row.update(self._state(), time=done, sent_time=sent, done_time=done, height_cm=height)
        self._log(row, event=True)
        return True

    def emergency(self) -> None:
        self.drone.emergency()
        self.safety.pose.airborne = False
        self.stopped_reason = "emergency"
        self._log({"time": self.clock(), "command": "EMERGENCY", "safety": "operator", **self._state()}, event=True)

    def _log(self, row: dict, event: bool = False) -> None:
        if self.logger:
            self.logger.log(row, is_event=event)

    # ---- loop -----------------------------------------------------------

    def _check_battery(self, now: float) -> None:
        if now - self._last_battery_check < self.battery_check_s:
            return
        self._last_battery_check = now
        self._battery = self.drone.battery()
        if (self._battery is not None and self._battery < self.safety.min_battery
                and self.safety.pose.airborne):
            self.send(Command(Action.LAND), source={"label": "auto_land_low_battery"})

    def run(self, frames: Iterable[np.ndarray] | None = None,
            max_seconds: float | None = None,
            keys: Callable[[], int] | None = None) -> str:
        """Run until the frames end, max_seconds pass, q or ESC is pressed."""
        import cv2

        frames = iter(frames if frames is not None else camera_frames())
        start = self.clock()
        n = 0  # frame counter (for the log, the drone does not recieve it)
        try:
            for frame in frames:
                now = self.clock()
                if max_seconds is not None and now - start > max_seconds:
                    self.stopped_reason = "time_limit"
                    break
                if self.mirror:
                    # TM flips the webcam preview by default, so the model was trained on mirrored images
                    frame = cv2.flip(frame, 1)
                self._check_battery(now)

                self._frame = frame
                label, conf, _ = self.model.predict(frame)
                hand = self.gate.hand_present(frame)
                decision = self.stability.update(label, conf, now, hand_present=hand)
                row = {"time": now, "frame": n, "label": label, "confidence": conf, "hand": hand,
                       "run_length": decision.run_length, "filter_reason": decision.reason}
                if decision.reason in ("no_hand", "blocked_class") and self.logger:
                    row["image"] = self.logger.save_image(frame)
                n += 1

                if decision.fire:
                    cmd = self.gestures.get(decision.fire)
                    if cmd is None:
                        row["filter_reason"] = "unmapped_class"
                        self._log(row)
                    else:
                        self.send(cmd, onset=decision.onset_time, source=row)
                        self.stability.reset()  # frames seen during the move are stale
                        # (the move blocks until the Tello answers "ok", so the frames that
                        # arrive meanwhile are old and must not count for the next gesture)
                        # T.S: maybe also drop a few frames from the camera buffer here? revisit
                else:
                    self._log(row)

                key = self._read_key(frame, label, conf, keys)
                if key == KEY_ESC:
                    self.emergency()
                    break
                if key == KEY_TAKEOFF:
                    self.send(Command(Action.TAKEOFF), source={"label": "key_t"})
                elif key == KEY_LAND:
                    self.send(Command(Action.LAND), source={"label": "key_l"})
                elif key == KEY_QUIT:
                    self.stopped_reason = "quit"
                    break
            else:
                self.stopped_reason = self.stopped_reason or "frames_ended"
        finally:
            self._frame = None
            if self.safety.pose.airborne and self.stopped_reason != "emergency":
                self.send(Command(Action.LAND), source={"label": "auto_land_on_exit"})
            if self.show:
                cv2.destroyAllWindows()
        return self.stopped_reason or "stopped"

    # TODO T.S: show which gestures are blocked (from the readiness check) in the window
    def _read_key(self, frame, label, conf, keys) -> int:
        if keys is not None:
            return keys()
        if not self.show:
            return -1
        import cv2
        view = frame.copy()
        p = self.safety.pose
        cv2.putText(view, f"{label} {conf:.0%}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(view, f"alt~{p.z:.0f}cm  bat {self._battery}%  t/l/q  ESC=stop",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("SkyTrAIner", view)
        return cv2.waitKey(1) & 0xFF
