"""Loads an image model exported from Teachable Machine as TensorFlow Lite.

Teachable Machine (Image project) > Export Model > TensorFlow Lite gives a
zip with a .tflite file and labels.txt. Both the floating point export
(model_unquant.tflite) and the quantized export (model.tflite) are accepted,
either as the zip itself or as an unzipped folder.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np


def _make_interpreter(model_bytes: bytes):
    errors = []
    for mod, attr in (("ai_edge_litert.interpreter", "Interpreter"),
                      ("tflite_runtime.interpreter", "Interpreter"),
                      ("tensorflow.lite", "Interpreter")):
        try:
            module = __import__(mod, fromlist=[attr])
            return getattr(module, attr)(model_content=model_bytes)
        except ImportError as e:
            errors.append(f"{mod}: {e}")
    raise ImportError("No TensorFlow Lite runtime found. Install one with "
                      "'pip install ai-edge-litert'. Details: " + "; ".join(errors))


def parse_labels(text: str) -> list[str]:
    """Teachable Machine writes one class per line as '0 Class name'."""
    # e.g. "0 Fist", "1 Thumb up". If someone edits the file by hand without
    # the numbers we just keep the whole line as the name.
    labels = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        head, _, rest = line.partition(" ")
        labels.append(rest.strip() if head.isdigit() and rest else line)
    return labels


def _read_export(path: Path) -> tuple[bytes, str]:
    if path.is_dir():
        files = {p.name: p.read_bytes() for p in path.iterdir() if p.is_file()}
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            files = {Path(n).name: z.read(n) for n in z.namelist()
                     if not n.endswith("/") and "__MACOSX" not in n}
    else:
        raise ValueError(f"{path} is neither a Teachable Machine zip nor a folder")
    tflite = [n for n in files if n.endswith(".tflite")]
    if not tflite:
        raise ValueError(f"No .tflite file in {path}")
    if "labels.txt" not in files:
        raise ValueError(f"No labels.txt in {path}")
    # T.S: TM gives model_unquant.tflite for floating point and model.tflite for the
    # quantized export. Prefer the float one, it is a bit more accurate.
    name = "model_unquant.tflite" if "model_unquant.tflite" in tflite else sorted(tflite)[0]
    return files[name], files["labels.txt"].decode("utf-8")


class GestureModel:
    """Wraps the student's Teachable Machine model.

    predict(frame) takes a BGR camera frame (as OpenCV gives it) and returns
    (label, confidence, probabilities).
    """

    def __init__(self, path: str | Path):
        model_bytes, labels_text = _read_export(Path(path))
        self.labels = parse_labels(labels_text)
        self._interp = _make_interpreter(model_bytes)
        self._interp.allocate_tensors()
        self._in = self._interp.get_input_details()[0]
        self._out = self._interp.get_output_details()[0]
        _, self.height, self.width, _ = self._in["shape"]  # TM image models are 224x224, but read it anyway
        n_out = int(np.prod(self._out["shape"]))
        if n_out != len(self.labels):
            raise ValueError(f"Model has {n_out} outputs but labels.txt has {len(self.labels)} classes")

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        return preprocess(frame_bgr, self.width, self.height, self._in["dtype"])

    def predict(self, frame_bgr: np.ndarray) -> tuple[str, float, np.ndarray]:
        x = self.preprocess(frame_bgr)
        self._interp.set_tensor(self._in["index"], x)
        self._interp.invoke()
        y = self._interp.get_tensor(self._out["index"])[0].astype(np.float32)
        if self._out["dtype"] == np.uint8:
            scale, zero = self._out.get("quantization", (1 / 255.0, 0))
            y = (y - zero) * (scale or 1 / 255.0)
        # T.S: TM exports already end with softmax, so normally this never runs.
        # Kept in case someone loads another model. Revisit / maybe remove.
        if y.min() < 0 or abs(float(y.sum()) - 1.0) > 0.05:  # logits, not probabilities
            e = np.exp(y - y.max())
            y = e / e.sum()
        i = int(np.argmax(y))
        return self.labels[i], float(y[i]), y


def preprocess(frame_bgr: np.ndarray, width: int, height: int, dtype) -> np.ndarray:
    """Centre-crop to a square, resize, BGR to RGB, and scale the way
    Teachable Machine does during training ((x / 127.5) - 1 for float models)."""
    # T.S: TM crops the webcam image to a square in the middle when it trains,
    # so we do the same here. If the predictions look off, this is the first place to look.
    import cv2

    h, w = frame_bgr.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    crop = frame_bgr[top:top + s, left:left + s]
    img = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if dtype == np.uint8:
        return img[np.newaxis].astype(np.uint8)
    return (img.astype(np.float32)[np.newaxis] / 127.5) - 1.0
