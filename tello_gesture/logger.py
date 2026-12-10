"""CSV log of every frame and every command: the raw data for evaluation."""

from __future__ import annotations

import csv
import time
from pathlib import Path

# one row per camera frame and one row per command, same columns for both
# (empty cells where something does not apply)
FIELDS = [
    "time", "frame", "label", "confidence", "hand", "run_length", "filter_reason",
    "command", "safety", "onset_time", "sent_time", "done_time",
    "battery", "height_cm", "est_x", "est_y", "est_z", "est_yaw", "drone", "image",
    "lab_phase", "expected",
]


class CsvLogger:
    def __init__(self, path: str | Path | None = None, frames: bool = True,
                 save_images: bool = True):
        if path is None:
            path = Path("logs") / time.strftime("session_%Y%m%d_%H%M%S.csv")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.frames = frames  # False logs only command events, for long sessions
        self.image_dir = self.path.with_name(self.path.stem + "_frames") if save_images else None
        self._n_images = 0
        self._f = open(self.path, "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        self._w.writeheader()

    def log(self, row: dict, is_event: bool = False) -> None:
        if not (self.frames or is_event):
            return
        self._w.writerow({k: _fmt(row.get(k)) for k in FIELDS})

    def save_image(self, frame) -> str | None:
        """Keep a small copy of the camera frame behind a command or a
        blocked gesture, for the session report."""
        if self.image_dir is None or frame is None:
            return None
        import cv2
        self.image_dir.mkdir(parents=True, exist_ok=True)
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (240, max(1, int(240 * h / w))), interpolation=cv2.INTER_AREA)
        name = f"evt_{self._n_images:04d}.jpg"
        self._n_images += 1
        cv2.imwrite(str(self.image_dir / name), small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return f"{self.image_dir.name}/{name}"

    def close(self) -> None:
        self._f.flush()
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _fmt(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return f"{v:.4f}"
    return "" if v is None else v
