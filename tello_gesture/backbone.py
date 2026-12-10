"""The frozen image network that turns a camera picture into 1280 numbers.

It is MobileNetV2 trained on ImageNet, without its last layer, stored as an
ONNX file inside the package (assets/mobilenet_v2_features.onnx) so the app
needs no internet and no deep-learning framework. scripts/export_backbone.py
makes the file from torchvision (same network the evaluation uses).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ASSET = "mobilenet_v2_features.onnx"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def asset_path(name: str) -> Path:
    """Works both from source and inside a PyInstaller exe."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    for p in (base / "tello_gesture" / "assets" / name, Path(__file__).resolve().parent / "assets" / name):
        if p.exists():
            return p
    raise FileNotFoundError(name)


class Backbone:
    size = 224

    def __init__(self, path: str | Path | None = None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self._s = ort.InferenceSession(str(path or asset_path(ASSET)), opts,
                                       providers=["CPUExecutionProvider"])
        self._in = self._s.get_inputs()[0].name

    def prepare(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Centre square crop, 224x224, RGB, ImageNet normalisation, NCHW."""
        import cv2
        h, w = frame_bgr.shape[:2]
        s = min(h, w)
        crop = frame_bgr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        img = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        return img.transpose(2, 0, 1)

    def features(self, frames_bgr) -> np.ndarray:
        x = np.stack([self.prepare(f) for f in frames_bgr]).astype(np.float32)
        out = []
        for i in range(0, len(x), 32):
            out.append(self._s.run(None, {self._in: x[i:i + 32]})[0])
        return np.concatenate(out).reshape(len(x), -1)
