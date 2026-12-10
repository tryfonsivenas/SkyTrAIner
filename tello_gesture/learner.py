"""The student's own model: a small network trained on the student's examples.

In the app the examples are hand keypoints (42 numbers, see handgate.py). The
evaluation also trains it on MobileNetV2 image features (backbone.py), for the
comparison reported in the paper.

Same recipe as Teachable Machine: Dense(100, relu) -> Dense(classes, softmax),
Adam with learning rate 0.001, batch 16, 50 epochs. Written in numpy so the
app does not need a deep-learning framework. Training on a few hundred
examples takes a couple of seconds on a laptop.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Head:
    def __init__(self, n_in: int, n_out: int, hidden: int = 100, seed: int = 0):
        r = np.random.default_rng(seed)
        self.W1 = (r.standard_normal((n_in, hidden)) * np.sqrt(2 / n_in)).astype(np.float32)
        self.b1 = np.zeros(hidden, np.float32)
        self.W2 = (r.standard_normal((hidden, n_out)) * np.sqrt(1 / hidden)).astype(np.float32)
        self.b2 = np.zeros(n_out, np.float32)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, x):
        h = np.maximum(0, x @ self.W1 + self.b1)
        z = h @ self.W2 + self.b2
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        return h, p / p.sum(1, keepdims=True)

    def predict(self, x):
        return self.forward(np.asarray(x, np.float32))[1]

    def fit(self, x, y, epochs=50, lr=1e-3, batch=16, seed=0, progress=None):
        x = np.asarray(x, np.float32)
        y = np.asarray(y)
        r = np.random.default_rng(seed)
        m = [np.zeros_like(p) for p in self.params()]
        v = [np.zeros_like(p) for p in self.params()]
        t = 0
        for ep in range(epochs):
            order = r.permutation(len(x))
            for i in range(0, len(x), batch):
                b = order[i:i + batch]
                xb, yb = x[b], y[b]
                h, p = self.forward(xb)
                g = p.copy()
                g[np.arange(len(b)), yb] -= 1
                g /= len(b)
                gW2 = h.T @ g
                gb2 = g.sum(0)
                gh = (g @ self.W2.T) * (h > 0)
                gW1 = xb.T @ gh
                gb1 = gh.sum(0)
                t += 1
                for k, (p_, gr) in enumerate(zip(self.params(), (gW1, gb1, gW2, gb2))):
                    m[k] = 0.9 * m[k] + 0.1 * gr
                    v[k] = 0.999 * v[k] + 0.001 * gr * gr
                    mh = m[k] / (1 - 0.9 ** t)
                    vh = v[k] / (1 - 0.999 ** t)
                    p_ -= lr * mh / (np.sqrt(vh) + 1e-7)
            if progress:
                progress((ep + 1) / epochs)
        return self


class StudentModel:
    """Feature extractor + the student's head. predict_features(vector) ->
    (label, confidence, probs). The extractor (backbone) is only needed for
    predict(frame); the app passes None and computes keypoints itself."""

    def __init__(self, backbone, labels, head: Head):
        self.backbone, self.labels, self.head = backbone, list(labels), head

    @classmethod
    def train(cls, backbone, examples: dict, progress=None, seed=0):
        """examples: label -> list of feature vectors (already computed)."""
        labels = list(examples)
        x = np.concatenate([np.asarray(examples[l], np.float32) for l in labels])
        y = np.concatenate([np.full(len(examples[l]), i) for i, l in enumerate(labels)])
        head = Head(x.shape[1], len(labels), seed=seed).fit(x, y, progress=progress, seed=seed)
        return cls(backbone, labels, head)

    def predict_features(self, f):
        p = self.head.predict(np.asarray(f, np.float32).reshape(1, -1))[0]
        i = int(p.argmax())
        return self.labels[i], float(p[i]), p

    def predict(self, frame_bgr):
        return self.predict_features(self.backbone.features([frame_bgr])[0])

    def save(self, path):
        np.savez(path, labels=json.dumps(self.labels), W1=self.head.W1, b1=self.head.b1,
                 W2=self.head.W2, b2=self.head.b2)

    @classmethod
    def load(cls, backbone, path, n_in=None):
        z = np.load(path)
        labels = json.loads(str(z["labels"]))
        if n_in is not None and z["W1"].shape[0] != n_in:
            raise ValueError("this model was made by another version of the app")
        head = Head(z["W1"].shape[0], len(labels))
        head.W1, head.b1, head.W2, head.b2 = z["W1"], z["b1"], z["W2"], z["b2"]
        return cls(backbone, labels, head)
