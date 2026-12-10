"""Simulated-student evaluation on HaGRID.

Each of the 231 "students" in evaluation/hagrid_manifest.json trains their own
gesture model the way Teachable Machine does: a frozen image backbone that
turns every picture into a feature vector, and a small dense head trained on
a handful of the student's own pictures per gesture plus a "None" class.
Every model is then tested on
  (a) the same student's other pictures       -> how well it works for its owner
  (b) 300 people it has never seen            -> a classmate using the same model
  (c) "no command" crops (relaxed hands, background)  -> commands sent by accident
and the readiness check, confidence thresholds and the hand gate are applied
to see how much each of them changes the result.

Usage (from the SkyTrAIner folder, inside .venv):
    python evaluation/run_eval.py                 # everything
    python evaluation/run_eval.py --students 20   # quick run on 20 students

Output: evaluation/results/  (per-student CSV, summary JSON, figures)

T.S: the backbone is torchvision MobileNetV2, NOT the exact network inside
Teachable Machine (TM uses a truncated MobileNet in tf.js). Same family, same
idea (frozen features + small head). Must say this clearly in the paper.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "hagrid512"
OUT = ROOT / "evaluation" / "results"
NONE = "none"

# what each HaGRID gesture does on the drone in this study
ACTION = {"like": "up", "dislike": "down", "fist": "forward", "palm": "back",
          "peace": "rotate_cw", "one": "rotate_ccw"}


# ---------------------------------------------------------------- crops

def square_crop(img, box, scale, rng=None, jitter=0.0):
    """Square crop around a normalised [x, y, w, h] box, `scale` times the box's
    longer side, as if the hand were close to a laptop camera."""
    H, W = img.shape[:2]
    x, y, w, h = box
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    side = max(w * W, h * H) * scale
    if rng is not None and jitter:
        cx += rng.uniform(-jitter, jitter) * side
        cy += rng.uniform(-jitter, jitter) * side
        side *= rng.uniform(1 - jitter, 1 + jitter)
    side = max(32, min(side, min(H, W)))
    x0 = int(round(min(max(cx - side / 2, 0), W - side)))
    y0 = int(round(min(max(cy - side / 2, 0), H - side)))
    s = int(round(side))
    return img[y0:y0 + s, x0:x0 + s]


def background_crop(img, boxes, rng, tries=20):
    """A crop that does not overlap any hand: the 'nobody is giving a command' view."""
    H, W = img.shape[:2]
    side = int(min(H, W) * 0.45)
    for _ in range(tries):
        x0, y0 = rng.randint(0, W - side), rng.randint(0, H - side)
        ok = True
        for (x, y, w, h) in boxes:
            bx0, by0, bx1, by1 = x * W, y * H, (x + w) * W, (y + h) * H
            if not (x0 + side < bx0 or bx1 < x0 or y0 + side < by0 or by1 < y0):
                ok = False
                break
        if ok:
            return img[y0:y0 + side, x0:x0 + side]
    return None


# ---------------------------------------------------------------- dataset

def build_samples(man, scale, seed):
    """One record per crop: (person, role, label, kind, image path, crop fn args)."""
    rng = random.Random(seed)
    samples = []
    for im in man["images"]:
        path = IMG_DIR / im["gesture"] / f"{im['id']}.jpg"
        for box, lab in zip(im["bboxes"], im["labels"]):
            if lab == im["gesture"]:
                samples.append(dict(person=im["user"], role=im["role"], label=lab, kind="gesture",
                                    path=str(path), box=box))
            elif lab == "no_gesture":
                samples.append(dict(person=im["user"], role=im["role"], label=NONE, kind="relaxed_hand",
                                    path=str(path), box=box))
        if rng.random() < 0.25:   # some background views, roughly one per four pictures
            samples.append(dict(person=im["user"], role=im["role"], label=NONE, kind="background",
                                path=str(path), box=None, boxes=im["bboxes"], seed=rng.randint(0, 10**9)))
    return samples


def load_crop(s, scale, cache):
    import cv2
    img = cache.get(s["path"])
    if img is None:
        img = cv2.imread(s["path"])
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cache.clear() if len(cache) > 64 else None
        cache[s["path"]] = img
    if s["kind"] == "background":
        return background_crop(img, s["boxes"], random.Random(s["seed"]))
    return square_crop(img, s["box"], scale)


# ---------------------------------------------------------------- features

def extract_features(samples, scale, device, batch=256, gate=False):
    """Frozen MobileNetV2 features (1280-d) for every crop, computed once."""
    import torch
    import torchvision
    from torchvision.models import MobileNet_V2_Weights

    import os
    weights = None if os.environ.get("TG_NO_PRETRAINED") else MobileNet_V2_Weights.IMAGENET1K_V2  # tests only
    net = torchvision.models.mobilenet_v2(weights=weights).features.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    hand_gate = None
    if gate:
        from tello_gesture.handgate import MediaPipeHandGate
        hand_gate = MediaPipeHandGate()

    import cv2
    feats = np.zeros((len(samples), 1280), np.float16)
    ok = np.zeros(len(samples), bool)
    hand = np.full(len(samples), -1, np.int8)
    cache, buf, idx = {}, [], []
    t0 = time.time()

    def flush():
        if not buf:
            return
        x = torch.from_numpy(np.stack(buf)).to(device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mean) / std
        with torch.no_grad():
            f = net(x).mean(dim=(2, 3)).cpu().numpy()
        feats[idx] = f.astype(np.float16)
        ok[idx] = True
        buf.clear(); idx.clear()

    for i, s in enumerate(samples):
        crop = load_crop(s, scale, cache)
        if crop is None or crop.size == 0:
            continue
        c = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
        if hand_gate is not None:
            hand[i] = int(hand_gate.hand_present(c[:, :, ::-1]))
        buf.append(c); idx.append(i)
        if len(buf) == batch:
            flush()
        if i % 5000 == 0:
            print(f"  features {i:,}/{len(samples):,}  {time.time() - t0:.0f} s", flush=True)
    flush()
    return feats, ok, hand


# ---------------------------------------------------------------- the student's model

def train_head(x, y, n_classes, device, epochs=50, lr=1e-3, batch=16, seed=0):
    """Teachable Machine style head: Dense(100, relu) -> Dense(n, softmax),
    Adam 0.001, batch 16, 50 epochs."""
    import torch
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 100), torch.nn.ReLU(),
                                torch.nn.Linear(100, n_classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X = torch.tensor(x, dtype=torch.float32, device=device)
    Y = torch.tensor(y, dtype=torch.long, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            loss = torch.nn.functional.cross_entropy(model(X[b]), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def predict(model, x, device):
    import torch
    with torch.no_grad():
        p = torch.softmax(model(torch.tensor(x, dtype=torch.float32, device=device)), 1)
    return p.cpu().numpy()


# ---------------------------------------------------------------- metrics

def outcome(pred, conf, true, threshold, none_id, blocked=()):
    """What the drone would do for one frame: 'correct', 'wrong' (a different
    command), 'missed' (no command for a real gesture) or 'false' (a command
    when there was none)."""
    fires = pred != none_id and conf >= threshold and pred not in blocked
    if true == none_id:
        return "false" if fires else "quiet"
    if not fires:
        return "missed"
    return "correct" if pred == true else "wrong"


def rates(rows):
    c = Counter(rows)
    g = c["correct"] + c["wrong"] + c["missed"]
    n = c["false"] + c["quiet"]
    return {"correct": c["correct"] / g if g else None, "wrong": c["wrong"] / g if g else None,
            "missed": c["missed"] / g if g else None, "false": c["false"] / n if n else None,
            "n_gesture": g, "n_none": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", type=int, default=None, help="use only the first N students")
    ap.add_argument("--shots", default="5,10,20", help="pictures per gesture used for training")
    ap.add_argument("--scale", type=float, default=3.0, help="crop size in hand-box lengths")
    ap.add_argument("--gate", action="store_true", help="also run the MediaPipe hand gate on every crop (slow)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    import torch
    device = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.loads((ROOT / "evaluation" / "hagrid_manifest.json").read_text())
    gestures = man["gestures"]
    classes = gestures + [NONE]
    cid = {c: i for i, c in enumerate(classes)}
    none_id = cid[NONE]
    students = man["students"][: a.students] if a.students else man["students"]
    keep = set(students) | set(man["testers"])
    man["images"] = [im for im in man["images"] if im["user"] in keep]

    print(f"device {device}; {len(students)} students, {len(man['testers'])} test persons", flush=True)
    feat_file = OUT / f"features_s{a.scale}_n{len(students)}{'_gate' if a.gate else ''}.npz"
    samples = build_samples(man, a.scale, a.seed)
    # T.S: first run on the PC started before the download had finished, so no
    # images -> empty results. Check the images are there before doing anything.
    paths = {s["path"] for s in samples}
    have = sum(Path(p).exists() for p in paths)
    print(f"{have:,} of {len(paths):,} images on disk", flush=True)
    if have < 0.95 * len(paths):
        raise SystemExit("Not enough images yet. Let FETCH_IMAGES finish (it can be run again "
                         "to fill gaps), then run this again.")
    cached = None
    if feat_file.exists():
        z = np.load(feat_file)
        if len(z["ok"]) == len(samples) and z["ok"].mean() >= 0.95:
            cached = z
        else:
            print("cached features are incomplete, computing them again", flush=True)
    if cached is not None:
        feats, ok, hand = cached["feats"], cached["ok"], cached["hand"]
        print(f"loaded cached features {feat_file.name}", flush=True)
    else:
        print(f"extracting features for {len(samples):,} crops", flush=True)
        feats, ok, hand = extract_features(samples, a.scale, device, gate=a.gate)
        np.savez_compressed(feat_file, feats=feats, ok=ok, hand=hand)
    print(f"{ok.sum():,} crops usable, {(~ok).sum():,} missing", flush=True)

    labels = np.array([cid[s["label"]] for s in samples])
    person = np.array([s["person"] for s in samples])
    role = np.array([s["role"] for s in samples])
    kind = np.array([s["kind"] for s in samples])

    tester_mask = ok & (role == "tester")
    Xt, Yt, Kt, Ht = feats[tester_mask].astype(np.float32), labels[tester_mask], kind[tester_mask], hand[tester_mask]

    shots_list = [int(s) for s in a.shots.split(",")]
    thresholds = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95]
    rows = []
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    for si, st in enumerate(students):
        m = ok & (person == st)
        idx_by_class = {c: np.where(m & (labels == cid[c]))[0] for c in classes}
        for shots in shots_list:
            if any(len(idx_by_class[c]) < shots + 3 for c in classes):
                continue
            tr, check, own = [], [], []
            for c in classes:
                ii = rng.permutation(idx_by_class[c])
                tr += list(ii[:shots])
                rest = ii[shots:]
                half = max(1, len(rest) // 2)
                check += list(rest[:half])      # the student's readiness check
                own += list(rest[half:])        # the student's later use
            model = train_head(feats[tr].astype(np.float32), labels[tr], len(classes), device,
                               seed=a.seed + si)
            # readiness check on the student's own fresh pictures
            pc = predict(model, feats[check].astype(np.float32), device)
            pred_c = pc.argmax(1)
            yc = labels[check]
            blocked, per_class = set(), {}
            for c in classes:
                k = cid[c]
                tp = int(((pred_c == k) & (yc == k)).sum())
                rec = tp / max(1, (yc == k).sum())
                prec = tp / max(1, (pred_c == k).sum())
                per_class[c] = (rec, prec)
                if c != NONE and (rec < 0.8 or prec < 0.8):
                    blocked.add(k)
            ready = per_class[NONE][0] >= 0.8 and per_class[NONE][1] >= 0.8 and len(blocked) < len(gestures)

            evals = {"own": (feats[own].astype(np.float32), labels[own], kind[own], hand[own]),
                     "others": (Xt, Yt, Kt, Ht)}
            for where, (X, Y, K, Hh) in evals.items():
                P = predict(model, X, device)
                pred, conf = P.argmax(1), P.max(1)
                for th in thresholds:
                    for check_on in (False, True):
                        for gate_on in ((False, True) if a.gate else (False,)):
                            out = []
                            for p, cf, y, hh in zip(pred, conf, Y, Hh):
                                if gate_on and hh == 0:
                                    o = outcome(none_id, 1.0, y, th, none_id)
                                else:
                                    o = outcome(p, cf, y, th, none_id, blocked if check_on else ())
                                out.append(o)
                            r = rates(out)
                            # false commands split by what the camera saw
                            fb = Counter(k for o, k in zip(out, K) if o == "false")
                            nb = Counter(k for o, k in zip(out, K) if o in ("false", "quiet"))
                            rows.append(dict(student=st, shots=shots, test=where, threshold=th,
                                             check=check_on, gate=gate_on, ready=ready,
                                             n_blocked=len(blocked), **r,
                                             false_relaxed=fb["relaxed_hand"] / max(1, nb["relaxed_hand"]),
                                             false_background=fb["background"] / max(1, nb["background"])))
        if si % 10 == 0:
            print(f"  student {si + 1}/{len(students)}  {time.time() - t0:.0f} s", flush=True)

    if not rows:
        raise SystemExit("No student had enough usable pictures, nothing to report.")
    import csv
    with open(OUT / "per_student.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    summary = summarise(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["headline"], indent=2))
    print(f"done in {time.time() - t0:.0f} s; results in {OUT}")


def summarise(rows):
    """Median and interquartile range over students for every setting."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["shots"], r["test"], r["threshold"], r["check"], r["gate"])].append(r)
    table = []
    for (shots, test, th, chk, gate), rs in sorted(groups.items()):
        entry = dict(shots=shots, test=test, threshold=th, check=chk, gate=gate, students=len(rs))
        for k in ("correct", "wrong", "missed", "false", "false_relaxed", "false_background"):
            v = np.array([r[k] for r in rs if r[k] is not None], float)
            if len(v):
                entry[k] = {"median": float(np.median(v)), "q1": float(np.percentile(v, 25)),
                            "q3": float(np.percentile(v, 75)), "mean": float(v.mean())}
        entry["ready_share"] = float(np.mean([r["ready"] for r in rs]))
        entry["blocked_mean"] = float(np.mean([r["n_blocked"] for r in rs]))
        table.append(entry)
    shots_max = max(r["shots"] for r in rows)
    head = {}
    for test in ("own", "others"):
        for th, chk in ((0.0, False), (0.7, False), (0.7, True), (0.9, True)):
            e = next((t for t in table if t["shots"] == shots_max and t["test"] == test
                      and t["threshold"] == th and t["check"] == chk and not t["gate"]), None)
            if e:
                head[f"{test} th{th} check{int(chk)}"] = {k: round(e[k]["median"], 3) for k in
                                                          ("correct", "wrong", "missed", "false") if k in e}
    return {"headline": head, "table": table}


if __name__ == "__main__":
    main()
