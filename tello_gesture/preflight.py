"""Pre-flight readiness check of the student's model.

Before the drone may fly, the student shows each gesture when asked. The
frames are run through the student's own model and the result is a report:
a confusion matrix, recall and precision per gesture, the pairs that get
mixed up, and a pass or fail per gesture. Gestures that fail are not allowed
to command the drone until the model is retrained.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .stability import norm


@dataclass
class ModelReport:
    labels: list[str]
    confusion: dict[str, dict[str, int]]          # shown gesture -> predicted -> frames
    wrong_confidences: dict[str, list[float]]     # predicted class -> confidences when wrong
    hand_rate: dict[str, float | None]            # shown gesture -> share of frames with a hand
    min_recall: float = 0.80      # T.S: 0.80 is a design choice, not tested yet. Sweep it in the paper
    min_precision: float = 0.80
    none_labels: list[str] = field(default_factory=lambda: ["none"])

    # ---- metrics --------------------------------------------------------

    def shown(self, label: str) -> int:
        return sum(self.confusion.get(label, {}).values())

    def recall(self, label: str) -> float | None:
        n = self.shown(label)
        return self.confusion[label].get(label, 0) / n if n else None

    def precision(self, label: str) -> float | None:
        predicted = sum(row.get(label, 0) for row in self.confusion.values())
        return self.confusion.get(label, {}).get(label, 0) / predicted if predicted else None

    def confusions(self, min_share: float = 0.05) -> list[tuple[str, str, float]]:
        """(shown, predicted, share of the shown frames), largest first."""
        out = []
        for shown, row in self.confusion.items():
            n = sum(row.values())
            for pred, c in row.items():
                if pred != shown and n and c / n >= min_share:
                    out.append((shown, pred, c / n))
        return sorted(out, key=lambda x: -x[2])

    def passed(self, label: str) -> bool:
        r, p = self.recall(label), self.precision(label)
        return r is not None and p is not None and r >= self.min_recall and p >= self.min_precision

    def is_none(self, label: str) -> bool:
        return norm(label) in {norm(x) for x in self.none_labels}

    def ready(self) -> bool:
        """True if at least one gesture passed and the None class is reliable."""
        gestures = [l for l in self.labels if not self.is_none(l)]
        none_ok = all(self.passed(l) for l in self.labels if self.is_none(l) and self.shown(l))
        return none_ok and any(self.passed(l) for l in gestures)

    # ---- output ---------------------------------------------------------

    def summary(self) -> str:
        lines = [f"{'gesture':<18}{'frames':>7}{'recall':>8}{'precis.':>8}{'hand':>7}  result"]
        for l in self.labels:
            r, p, h = self.recall(l), self.precision(l), self.hand_rate.get(l)
            f = lambda v: "   -" if v is None else f"{v:6.0%}"
            lines.append(f"{l:<18}{self.shown(l):>7}{f(r):>8}{f(p):>8}{f(h):>7}  "
                         f"{'PASS' if self.passed(l) else 'RETRAIN'}")
        for shown, pred, share in self.confusions():
            lines.append(f"  {shown} was read as {pred} in {share:.0%} of its frames")
        for l in self.labels:
            h = self.hand_rate.get(l)
            if h is not None and self.is_none(l) is False and h < 0.5 and (self.recall(l) or 0) >= 0.5:
                lines.append(f"  {l}: recognised although a hand was visible in only {h:.0%} of "
                             "frames, so the model may be looking at something else")
        lines.append("READY TO FLY" if self.ready() else "NOT READY: retrain the model")
        return "\n".join(lines)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelReport":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def check_model(model, frames_by_gesture: dict[str, Iterable[np.ndarray]], gate=None,
                mirror: bool = False, min_recall: float = 0.80, min_precision: float = 0.80,
                none_labels: Iterable[str] = ("none",)) -> ModelReport:
    """Run labelled frames (gesture shown -> frames) through the student's model."""
    import cv2

    labels = list(model.labels)
    confusion = {l: {} for l in frames_by_gesture}
    wrong = {l: [] for l in labels}
    hand_rate: dict[str, float | None] = {}
    for shown, frames in frames_by_gesture.items():
        hands, n = 0, 0
        for frame in frames:
            if mirror:
                frame = cv2.flip(frame, 1)
            pred, conf, _ = model.predict(frame)
            confusion[shown][pred] = confusion[shown].get(pred, 0) + 1
            if norm(pred) != norm(shown):
                wrong.setdefault(pred, []).append(float(conf))
            if gate is not None:
                present = gate.hand_present(frame)
                if present is not None:
                    hands += bool(present)
            n += 1
        hand_rate[shown] = (hands / n) if (gate is not None and gate.name != "off" and n) else None
    # put the confusion keys on the model's own spelling of each class
    canon = {norm(l): l for l in labels}
    confusion = {canon.get(norm(k), k): v for k, v in confusion.items()}
    hand_rate = {canon.get(norm(k), k): v for k, v in hand_rate.items()}
    return ModelReport(labels=[l for l in labels if l in confusion] + [k for k in confusion if k not in labels],
                       confusion=confusion, wrong_confidences=wrong, hand_rate=hand_rate,
                       min_recall=min_recall, min_precision=min_precision, none_labels=list(none_labels))


# T.S: 3 seconds per gesture gives ~45-90 frames depending on the laptop. Enough?
def record_live(labels: list[str], frames: Iterable[np.ndarray], seconds: float = 3.0,
                rest: float = 2.0, show: bool = True) -> dict[str, list[np.ndarray]]:
    """Guided recording: 'Get ready: Fist', then 'SHOW: Fist' for a few seconds,
    for every class. Returns the frames captured for each class."""
    import time
    import cv2

    it = iter(frames)
    out: dict[str, list[np.ndarray]] = {}
    for label in labels:
        for phase, dur in (("Get ready", rest), ("SHOW", seconds)):
            end = time.monotonic() + dur
            while time.monotonic() < end:
                frame = next(it, None)
                if frame is None:
                    return out
                if phase == "SHOW":
                    out.setdefault(label, []).append(frame)
                if show:
                    view = cv2.flip(frame, 1)
                    color = (0, 200, 0) if phase == "SHOW" else (0, 200, 255)
                    cv2.putText(view, f"{phase}: {label}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
                    cv2.putText(view, f"{max(0, end - time.monotonic()):.0f}s", (10, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                    cv2.imshow("SkyTrAIner: readiness check", view)
                    cv2.waitKey(1)
    if show:
        cv2.destroyAllWindows()
    return out
