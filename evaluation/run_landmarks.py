"""Hand keypoints (MediaPipe) for every crop of the benchmark, for the
comparison with a keypoint classifier (the approach of gesture-control projects
that classify MediaPipe landmarks). Needs the images; CPU only, about 20-40 min.

    python evaluation/run_landmarks.py
Output: evaluation/results/landmarks_s3.0_n231.npz  (lm: N x 42, has: N)
Then: python evaluation/run_benchmark.py --features landmarks
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_eval import OUT, ROOT, build_samples, load_crop  # noqa: E402


def main():
    import cv2
    from tello_gesture.handgate import MediaPipeHandGate
    scale = 3.0
    man = json.loads((ROOT / "evaluation" / "hagrid_manifest.json").read_text())
    keep = set(man["students"]) | set(man["testers"])
    man["images"] = [im for im in man["images"] if im["user"] in keep]
    samples = build_samples(man, scale, 7)
    gate = MediaPipeHandGate()
    lm = np.zeros((len(samples), 42), np.float32)
    has = np.zeros(len(samples), bool)
    cache, t0 = {}, time.time()
    for i, s in enumerate(samples):
        crop = load_crop(s, scale, cache)
        if crop is None or crop.size == 0:
            continue
        c = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
        v = gate.landmarks(c[:, :, ::-1])
        if v is not None:
            lm[i], has[i] = v, True
        if i % 5000 == 0:
            print(f"  {i:,}/{len(samples):,}  {time.time() - t0:.0f} s", flush=True)
    out = OUT / f"landmarks_s{scale}_n{len(man['students'])}.npz"
    np.savez_compressed(out, lm=lm, has=has)
    print(f"saved {out.name}: hand found in {has.mean():.1%} of crops", flush=True)


if __name__ == "__main__":
    main()
