"""Second evaluation: what the drone actually does, not single frames.

run_eval.py scores single camera frames. The app never acts on one frame:
a command is sent only when the same movement is recognised in several
frames in a row, above a confidence level, with a hand in view, and only
for movements that passed the student's test. This script replays short
"camera streams" (2 seconds, 15 frames per second) built from the student's
and other people's pictures and records the FIRST command the drone would
receive in each stream.

Streams are built from blocks: one picture is repeated 1 to 5 times before
the next, because real camera frames are similar to their neighbours.
T.S: this is still kinder than a real camera (a real hand pose that fools
the model stays wrong for longer). Say so in the limitations.

Reuses the features cached by run_eval.py, so it needs no GPU and takes a
few minutes:  python evaluation/run_streams.py
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from run_eval import NONE, OUT, ROOT, build_samples, predict, train_head

FPS, SECONDS = 15, 2.0
FRAMES = int(FPS * SECONDS)

# the settings compared in the paper, from nothing to the full chain
SETTINGS = [
    ("A raw model", dict(th=0.0, k=1, gate=False, check=False)),
    ("B + confidence 70%", dict(th=0.7, k=1, gate=False, check=False)),
    ("C + 4 stable frames", dict(th=0.7, k=4, gate=False, check=False)),
    ("D + hand gate", dict(th=0.7, k=4, gate=True, check=False)),
    ("E + student's test", dict(th=0.7, k=4, gate=True, check=True)),
]


def make_streams(n_items, n_streams, rng, frames=FRAMES):
    """Index sequences into a pool of n_items pictures, in blocks of 1-5 repeats."""
    out = np.empty((n_streams, frames), np.int64)
    for s in range(n_streams):
        i = 0
        while i < frames:
            j = rng.integers(n_items)
            r = rng.integers(1, 6)
            out[s, i:i + r] = j
            i += r
    return out


def first_command(pred, conf, hand, stream, th, k, gate, blocked, none_id):
    """Replay one stream through the app's decision rule; return the class id
    of the first command sent, or -1 if none was sent."""
    ok = (pred[stream] != none_id) & (conf[stream] >= th)
    if gate:
        ok &= hand[stream] != 0
    return _first_run(pred[stream].tolist(), ok.tolist(), k, blocked)


def _first_run(p, ok, k, blocked):
    # same rule as stability.py: k frames in a row of the same allowed movement
    cand, run = -1, 0
    for pi, oi in zip(p, ok):
        if not oi or pi in blocked:
            cand, run = -1, 0
            continue
        if pi == cand:
            run += 1
        else:
            cand, run = pi, 1
        if run >= k:
            return int(pi)
    return -1


def score(P, Y, H, groups, classes, none_id, rng, n_streams, th, k, gate, blocked):
    """groups: class id -> list of index arrays (one array per person)."""
    pred, conf = P.argmax(1), P.max(1)
    res = {"correct": 0, "wrong": 0, "missed": 0, "false": 0, "quiet": 0}
    per_class = defaultdict(Counter)
    for cls, pools in groups.items():
        pools = [p for p in pools if len(p)]
        if not pools:
            continue
        for s in range(n_streams):
            pool = pools[rng.integers(len(pools))]
            st = pool[make_streams(len(pool), 1, rng)[0]]
            fired = first_command(pred, conf, H, st, th, k, gate, blocked, none_id)
            if cls == none_id:
                key = "quiet" if fired == -1 else "false"
            else:
                key = "missed" if fired == -1 else ("correct" if fired == cls else "wrong")
            res[key] += 1
            per_class[classes[cls]][key] += 1
    g = res["correct"] + res["wrong"] + res["missed"]
    n = res["false"] + res["quiet"]
    return ({"correct": res["correct"] / g, "wrong": res["wrong"] / g, "missed": res["missed"] / g,
             "false": res["false"] / n if n else None}, per_class)


def stream_check(P, Y, H, check_groups, classes, none_id, rng, th, k, gate, n=60):
    """The student's test, judged the way the app decides: a movement is
    blocked if, in 2-second streams of the student's own test pictures, it
    is sent for the right movement less than 60% of the time, or it is sent
    by mistake (for another movement or for 'nothing') more than 10% of the time."""
    pred, conf = P.argmax(1), P.max(1)
    sent_as = defaultdict(Counter)   # shown class -> fired class counts
    for cls, pool in check_groups.items():
        if not len(pool):
            continue
        for st in make_streams(len(pool), n, rng):
            sent_as[cls][first_command(pred, conf, H, pool[st], th, k, gate, set(), none_id)] += 1
    blocked = set()
    for g in range(len(classes)):
        if g == none_id:
            continue
        hit = sent_as[g][g] / max(1, n)
        intruded = sum(sent_as[c][g] for c in sent_as if c != g) / max(1, n * (len(sent_as) - 1))
        if hit < 0.6 or intruded > 0.10:
            blocked.add(g)
    return blocked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=150, help="streams per movement per student")
    ap.add_argument("--shots", default="5,10,20")
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--students", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    import torch
    device = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    man = json.loads((ROOT / "evaluation" / "hagrid_manifest.json").read_text())
    students = man["students"][: a.students] if a.students else man["students"]
    keep = set(students) | set(man["testers"])
    man["images"] = [im for im in man["images"] if im["user"] in keep]
    classes = man["gestures"] + [NONE]
    cid = {c: i for i, c in enumerate(classes)}
    none_id = cid[NONE]

    cands = sorted(OUT.glob(f"features_s{a.scale}_n{len(students)}*.npz"), key=lambda p: "_gate" not in p.name)
    if not cands:
        raise SystemExit("Run run_eval.py first (it computes the features this script reuses).")
    z = np.load(cands[0])
    feats, ok, hand = z["feats"], z["ok"], z["hand"]
    samples = build_samples(man, a.scale, 7)            # same seed as run_eval.py
    assert len(samples) == len(ok), "features do not match the manifest"
    has_gate = (hand >= 0).any()
    print(f"{cands[0].name}: {ok.sum():,} crops, hand gate data: {has_gate}", flush=True)

    labels = np.array([cid[s["label"]] for s in samples])
    person = np.array([s["person"] for s in samples])
    role = np.array([s["role"] for s in samples])

    tmask = ok & (role == "tester")
    t_idx = np.where(tmask)[0]
    Xt, Yt, Ht = feats[t_idx].astype(np.float32), labels[t_idx], hand[t_idx]
    pos_t = {int(i): j for j, i in enumerate(t_idx)}
    t_groups = {}
    for c in range(len(classes)):
        pools = []
        for p in man["testers"]:
            ii = np.where(tmask & (person == p) & (labels == c))[0]
            if len(ii):
                pools.append(np.array([pos_t[int(i)] for i in ii]))
        t_groups[c] = pools

    rng = np.random.default_rng(a.seed)
    rows, per_class_rows = [], []
    t0 = time.time()
    for si, st in enumerate(students):
        m = ok & (person == st)
        by = {c: np.where(m & (labels == c))[0] for c in range(len(classes))}
        for shots in [int(x) for x in a.shots.split(",")]:
            if any(len(by[c]) < shots + 6 for c in by):
                continue
            tr, chk, own = [], {}, {}
            for c, ii in by.items():
                ii = rng.permutation(ii)
                tr += list(ii[:shots])
                rest = ii[shots:]
                h = len(rest) // 2
                chk[c], own[c] = rest[:h], rest[h:]
            model = train_head(feats[tr].astype(np.float32), labels[tr], len(classes), device, seed=a.seed + si)
            own_all = np.concatenate(list(own.values()))
            P_own = predict(model, feats[own_all].astype(np.float32), device)
            pos = {int(i): j for j, i in enumerate(own_all)}
            own_groups = {c: [np.array([pos[int(i)] for i in own[c]])] for c in own}
            chk_all = np.concatenate(list(chk.values()))
            P_chk = predict(model, feats[chk_all].astype(np.float32), device)
            pos_c = {int(i): j for j, i in enumerate(chk_all)}
            chk_groups = {c: np.array([pos_c[int(i)] for i in chk[c]]) for c in chk}
            P_t = predict(model, Xt, device)

            for name, s in SETTINGS:
                if s["gate"] and not has_gate:
                    continue
                blocked = set()
                if s["check"]:
                    blocked = stream_check(P_chk, labels[chk_all], hand[chk_all], chk_groups, classes,
                                           none_id, rng, s["th"], s["k"], s["gate"])
                for test, (P, Y, H, groups) in {
                        "own": (P_own, labels[own_all], hand[own_all], own_groups),
                        "others": (P_t, Yt, Ht, t_groups)}.items():
                    r, pc = score(P, Y, H, groups, classes, none_id, rng, a.streams,
                                  s["th"], s["k"], s["gate"], blocked)
                    rows.append(dict(student=st, shots=shots, test=test, setting=name,
                                     blocked=len(blocked), **r))
                    for cname, cnt in pc.items():
                        per_class_rows.append(dict(student=st, shots=shots, test=test, setting=name,
                                                   movement=cname, blocked=cid[cname] in blocked, **cnt))
        if si % 20 == 0:
            print(f"  student {si + 1}/{len(students)}  {time.time() - t0:.0f} s", flush=True)

    # T.S: no pandas on the lab PC, plain csv is enough here
    import csv
    metrics = ["correct", "wrong", "missed", "false", "blocked"]

    def write(path, rs, fields):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rs:
                w.writerow({k: r.get(k, 0) for k in fields})

    write(OUT / "streams_per_student.csv", rows, ["student", "shots", "test", "setting"] + metrics)
    write(OUT / "streams_per_movement.csv", per_class_rows,
          ["student", "shots", "test", "setting", "movement", "blocked",
           "correct", "wrong", "missed", "false", "quiet"])
    groups = defaultdict(list)
    for r in rows:
        groups[(r["shots"], r["test"], r["setting"])].append(r)
    summ = []
    for (shots, test, name), rs in sorted(groups.items()):
        d = dict(shots=shots, test=test, setting=name, students=len(rs))
        for m in metrics:
            v = np.array([r[m] for r in rs if r[m] is not None], float)
            d[m + "_median"] = round(float(np.median(v)), 3) if len(v) else ""
            d[m + "_mean"] = round(float(v.mean()), 3) if len(v) else ""
        summ.append(d)
    write(OUT / "streams_summary.csv", summ, list(summ[0].keys()))
    print(f"{'shots':>5} {'test':<7} {'setting':<22}" + "".join(f"{m:>9}" for m in metrics) + "  (medians)")
    for d in summ:
        print(f"{d['shots']:>5} {d['test']:<7} {d['setting']:<22}"
              + "".join(f"{d[m + '_median']:>9}" for m in metrics))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
