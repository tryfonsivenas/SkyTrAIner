"""The hand detector (MediaPipe Hand Landmarker).

The app uses it twice. It gives the 21 hand keypoints that the student's model
learns from (see keypoints()), and it is the hand-presence gate: no hand in
view means no command. The gate idea comes from image models: a model trained by a student on a few dozen webcam images often learns the
background, the sleeve or the lighting instead of the hand. The gate runs a
second, pre-trained hand detector that knows nothing about the student's
classes. A gesture frame counts only if a hand is really in view, and every
disagreement ("the model said Fist, but there was no hand") is logged so it
can be shown back to the student.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
DEFAULT_MODEL_PATH = Path.home() / ".cache" / "tello_gesture" / "hand_landmarker.task"
# T.S: schools often have no internet on the lab laptops. Copy the .task file with a USB
# stick and pass --hand-model. Put this in INSTALL (done?).


class HandGate:
    """Base class: no opinion (None), so the gate is not applied."""
    name = "off"

    def hand_present(self, frame_bgr: np.ndarray) -> bool | None:
        return None

    def close(self) -> None: ...


class MediaPipeHandGate(HandGate):
    """Hand detector from MediaPipe (Hand Landmarker task).

    The detector file (about 8 MB) is downloaded once to the user's cache
    folder, or can be given as model_path for classrooms without internet.
    """
    name = "mediapipe"

    def __init__(self, model_path: str | Path | None = None, min_confidence: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                urllib.request.urlretrieve(HAND_MODEL_URL, path)
            except Exception as e:
                raise RuntimeError(
                    f"Could not download the hand detector. Download {HAND_MODEL_URL} "
                    f"by hand and pass its path as model_path. ({e})")
        self._mp = mp
        self._detector = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(path)),
                num_hands=2, min_hand_detection_confidence=min_confidence))
        # num_hands=2: if two kids are in the frame we still say "hand present".
        # T.S: is that what we want? Maybe 1 is safer. Revisit.

    def hand_present(self, frame_bgr: np.ndarray) -> bool:
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        return bool(self._detector.detect(image).hand_landmarks)

    def keypoints(self, frame_bgr: np.ndarray):
        """The 21 points of the largest hand.

        Returns (vector, points): vector is 42 numbers, the (x, y) of each point
        relative to the wrist and scaled so the largest value is 1; points are the
        raw (x, y) positions in the picture (0..1), for drawing the hand skeleton.
        Both are None when no hand is seen. The app's model learns from the vector."""
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        hands = self._detector.detect(image).hand_landmarks
        if not hands:
            return None, None

        def size(h):
            xs = [p.x for p in h]; ys = [p.y for p in h]
            return (max(xs) - min(xs)) * (max(ys) - min(ys))
        h = max(hands, key=size)
        raw = np.array([[p.x, p.y] for p in h], np.float32)
        pts = raw - raw[0]
        m = np.abs(pts).max()
        return (pts / m if m > 0 else pts).reshape(-1), raw

    def landmarks(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Only the 42-number vector (used by the evaluation)."""
        return self.keypoints(frame_bgr)[0]

    def close(self) -> None:
        self._detector.close()
