"""Benchmark v2: the evaluation reported in the paper.

Changes from run_eval.py / run_streams.py (first version), after an outside review:

1. Split by photo. One HaGRID photo can give several crops (the gesture, the
   other, relaxed hand, a piece of background). All crops of a photo now go to
   the same set (training, the student's test, or later use), so no part of a
   training photo is ever used for testing.
2. The learner is the one the app uses (tello_gesture.learner.Head, numpy),
   not a PyTorch copy of it.
3. Settings A to E are scored on the very same streams (common random numbers),
   so differences between settings are not sampling noise.
4. The 5/10/20 example curve is also reported on one common subset of people
   (those with enough photos for 20 examples), so the people do not change
   along the curve.
5. Besides medians: means, interquartile ranges, the share of people with at
   least one command when no gesture was shown, and bootstrap confidence
   intervals (over people, not over streams) for the paired differences
   between settings.

Version 3 (--design nested, the default) after a second review:

6. One split per person, made for 20 examples. The 5 and 10 training photos are
   the first 5 and 10 of those 20, and the student's test, the later-use data
   and all streams are the same for 5, 10 and 20 examples, for the same people.
7. Unwanted commands are also scored on "nothing" streams of one kind only:
   a relaxed hand, or no hand (background).
8. bench_readiness*.csv: for every person and movement, the decision of the
   student's test against how the movement really does in later use before any
   blocking (setting D, own later-use streams, the same 60% / 10% rule).
Bootstrap: 2,000 resamples of people, percentile intervals, seed 5.
--design independent reproduces version 2.

It reuses the features cached by run_eval.py (no GPU, no images needed):
    python evaluation/run_benchmark.py
Outputs in evaluation/results/: bench_per_person.csv, bench_per_movement.csv,
bench_frames.csv, bench_summary.csv, bench_differences.csv, bench_log lines.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_eval import NONE, OUT, ROOT, build_samples  # noqa: E402
from tello_gesture.learner import Head  # noqa: E402

FPS, SECONDS = 15, 2.0
FRAMES = int(FPS * SECONDS)
SETTINGS = [
    ("A model alone", dict(th=0.0, k=1, gate=False, check=False)),
    ("B + confidence 0.70", dict(th=0.7, k=1, gate=False, check=False)),
    ("C + 4 stable frames", dict(th=0.7, k=4, gate=False, check=False)),
    ("D + hand detector", dict(th=0.7, k=4, gate=True, check=False)),
    ("E + student's test", dict(th=0.7, k=4, gate=True, check=True)),
]
FRAME_SETTINGS = [("model alone", 0.0, False), ("hand detector", 0.0, True),
                  ("confidence 0.70", 0.7, False), ("confidence 0.70 and detector", 0.7, True)]


def make_stream(n, rng, frames=FRAMES):
    out = np.empty(frames, np.int64)
    i = 0
    while i < frames:
        r = int(rng.integers(1, 6))
        out[i:i + r] = int(rng.integers(n))
        i += r
    return out


def first_command(pred, ok, k, blocked):
    """pred, ok: python lists for one stream. Same rule as stability.py."""
    cand, run = -1, 0
    for p, o in zip(pred, ok):
        if not o or p in blocked:
            cand, run = -1, 0
            continue
        run = run + 1 if p == cand else 1
        cand = p
        if run >= k:
            return p
    return -1


def run_setting(P, H, streams, none_id, th, k, gate, blocked):
    """streams: class -> list of index arrays into P/H. Returns class -> Counter of fired."""
    pred, conf = P.argmax(1), P.max(1)
    valid = (pred != none_id) & (conf >= th)
    if gate:
        valid &= H != 0
    out = {}
    for c, sts in streams.items():
        cnt = Counter()
        for st in sts:
            cnt[first_command(pred[st].tolist(), valid[st].tolist(), k, blocked)] += 1
        out[c] = cnt
    return out


def rates(fired, none_id):
    g = Counter(); n = Counter()
    for c, cnt in fired.items():
        for f, v in cnt.items():
            if c == none_id:
                n["false" if f != -1 else "quiet"] += v
            else:
                g["missed" if f == -1 else ("correct" if f == c else "wrong")] += v
    G, N = sum(g.values()), sum(n.values())
    return {"correct": g["correct"] / G, "wrong": g["wrong"] / G, "missed": g["missed"] / G,
            "false": n["false"] / N if N else float("nan"), "false_n": n["false"], "none_streams": N}


def student_test(P, H, streams, none_id, n_classes, th, k, gate):
    fired = run_setting(P, H, streams, none_id, th, k, gate, set())
    blocked = set()
    for g in range(n_classes):
        if g == none_id or g not in fired:
            continue
        n = sum(fired[g].values())
        hit = fired[g][g] / n
        others = [c for c in fired if c != g]
        intr = sum(fired[c][g] for c in others) / max(1, sum(sum(fired[c].values()) for c in others))
        if hit < 0.6 or intr > 0.10:
            blocked.add(g)
    return blocked


def split_by_photo(idx, labels, paths, none_id, shots, rng, gestures_ids):
    """idx: this person's usable crops. Returns dict set -> class -> crop indices,
    with every photo in exactly one set, or None if the person has too few photos."""
    photos = defaultdict(list)
    for i in idx:
        photos[paths[i]].append(i)
    # a photo belongs to the gesture its gesture crop shows
    by_g = defaultdict(list)
    for ph, ii in photos.items():
        gl = [labels[i] for i in ii if labels[i] != none_id]
        if gl:
            by_g[gl[0]].append(ph)
    if any(len(by_g[g]) < shots + 6 for g in gestures_ids):
        return None
    sets = {"train": [], "check": [], "own": []}
    for g in gestures_ids:
        phs = list(rng.permutation(by_g[g]))
        rest = phs[shots:]
        h = len(rest) // 2
        sets["train"] += phs[:shots]; sets["check"] += rest[:h]; sets["own"] += rest[h:]
    out = {}
    for name, phs in sets.items():
        cls = defaultdict(list)
        for ph in phs:
            for i in photos[ph]:
                cls[labels[i]].append(i)
        out[name] = cls
    # training uses `shots` examples of "nothing" too, taken from the training photos
    nn = out["train"].get(none_id, [])
    if len(nn) < shots or len(out["check"].get(none_id, [])) < 3 or len(out["own"].get(none_id, [])) < 3:
        return None
    out["train"][none_id] = list(rng.permutation(nn)[:shots])
    for g in gestures_ids:
        out["train"][g] = out["train"][g][:shots]
    return out


def frame_metrics(P, Y, H, K, none_id, th, gate):
    pred, conf = P.argmax(1), P.max(1)
    fires = (pred != none_id) & (conf >= th)
    if gate:
        fires &= H != 0
    g = Y != none_id
    r = {"correct": float(np.mean(fires[g] & (pred[g] == Y[g]))),
         "wrong": float(np.mean(fires[g] & (pred[g] != Y[g]))),
         "missed": float(np.mean(~fires[g]))}
    for kname in ("background", "relaxed_hand"):
        m = (~g) & (K == kname)
        r["false_" + kname] = float(np.mean(fires[m])) if m.any() else float("nan")
    return r


def boot_ci(x, rng, n=2000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (float("nan"),) * 3
    b = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=150)
    ap.add_argument("--shots", default="5,10,20")
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--design", choices=["nested", "independent"], default="nested",
                    help="nested (v3, the paper): one split per person with 20 examples, the 5 and 10 "
                         "training photos taken from the 20, the same test data and streams for all three; "
                         "independent (v2): a new split for each number of examples")
    ap.add_argument("--students", type=int, default=None)
    ap.add_argument("--features", choices=["image", "landmarks"], default="image",
                    help="image: MobileNetV2 features (the app); landmarks: MediaPipe keypoints (comparison)")
    a = ap.parse_args()

    man = json.loads((ROOT / "evaluation" / "hagrid_manifest.json").read_text())
    students = man["students"][: a.students] if a.students else man["students"]
    keep = set(students) | set(man["testers"])
    man["images"] = [im for im in man["images"] if im["user"] in keep]
    classes = man["gestures"] + [NONE]
    cid = {c: i for i, c in enumerate(classes)}
    none_id = cid[NONE]
    gids = [cid[g] for g in man["gestures"]]

    cands = sorted(OUT.glob(f"features_s{a.scale}_n{len(students)}*.npz"), key=lambda p: "_gate" not in p.name)
    if not cands:
        raise SystemExit("Run run_eval.py first (it computes the features this script reuses).")
    z = np.load(cands[0])
    feats, ok, hand = z["feats"].astype(np.float32), z["ok"], z["hand"]
    samples = build_samples(man, a.scale, 7)
    assert len(samples) == len(ok), "features do not match the manifest"
    has_gate = bool((hand >= 0).any())
    if a.features == "landmarks":
        lz = np.load(OUT / f"landmarks_s{a.scale}_n{len(students)}.npz")
        feats = lz["lm"].astype(np.float32)
        # a keypoint classifier sees nothing without a detected hand: that frame gives no command
        hand = lz["has"].astype(np.int8)
        has_gate = True
        print("comparison run on MediaPipe keypoints (42 numbers per crop)", flush=True)
    print(f"{cands[0].name}: {ok.sum():,} crops, hand detector data: {has_gate}", flush=True)

    labels = np.array([cid[s["label"]] for s in samples])
    person = np.array([s["person"] for s in samples])
    role = np.array([s["role"] for s in samples])
    kind = np.array([s["kind"] for s in samples])
    paths = np.array([s["path"] for s in samples])

    # other people: one pool per person and class
    t_idx = np.where(ok & (role == "tester"))[0]
    Xt, Yt, Ht, Kt = feats[t_idx], labels[t_idx], hand[t_idx], kind[t_idx]
    t_pools = defaultdict(list)
    tpos = {int(i): j for j, i in enumerate(t_idx)}
    for p in man["testers"]:
        for c in range(len(classes)):
            ii = np.where((person[t_idx] == p) & (Yt == c))[0]
            if len(ii):
                t_pools[c].append(ii)

    shots_list = [int(x) for x in a.shots.split(",")]
    maxs = max(shots_list)
    per_person, per_move, frames_rows, readiness_rows = [], [], [], []
    eligible = defaultdict(set)
    t0 = time.time()

    def prepare(idx, si, shots):
        """Split by photo and build the fixed streams. Returns None if too few photos."""
        rng = np.random.default_rng([a.seed, si, shots])
        sp = split_by_photo(idx, labels, paths, none_id, shots, rng, gids)
        if sp is None:
            return None
        pidx, pcls = {}, {}
        for name in ("check", "own"):
            ii = np.concatenate([np.asarray(sp[name][c], int) for c in range(len(classes)) if sp[name].get(c)])
            pos = {int(i): j for j, i in enumerate(ii)}
            pidx[name] = ii
            pcls[name] = {c: np.array([pos[int(i)] for i in sp[name][c]]) for c in range(len(classes)) if sp[name].get(c)}
        srng = np.random.default_rng([a.seed, si, shots, 1])
        chk = {c: [pl[make_stream(len(pl), srng)] for _ in range(60)] for c, pl in pcls["check"].items()}
        own = {c: [pl[make_stream(len(pl), srng)] for _ in range(a.streams)] for c, pl in pcls["own"].items()}
        oth = {}
        for c, pls in t_pools.items():
            lst = []
            for _ in range(a.streams):
                pl = pls[int(srng.integers(len(pls)))]
                lst.append(pl[make_stream(len(pl), srng)])
            oth[c] = lst
        # v3: "nothing" streams of one kind only (relaxed hand / no hand), for the split of
        # unwanted commands; their own random generator, so the streams above stay as in v2
        krng = np.random.default_rng([a.seed, si, shots, 2])
        pure = {}
        nn = pcls["own"].get(none_id, np.array([], int))
        for kname in ("relaxed_hand", "background"):
            pl = np.array([j for j in nn if kind[pidx["own"][j]] == kname], int)
            if len(pl):
                pure[kname] = [pl[make_stream(len(pl), krng)] for _ in range(a.streams)]
        return dict(sp=sp, pidx=pidx, chk=chk, own=own, oth=oth, pure=pure)

    for si, st in enumerate(students):
        idx = np.where(ok & (person == st))[0]
        base = prepare(idx, si, maxs) if a.design == "nested" else None
        if a.design == "nested" and base is None:
            continue
        for shots in shots_list:
            if a.design == "nested":
                # the same people, the same test data and streams for every number of examples;
                # the 5 training photos are among the 10, and the 10 among the 20
                pr = base
                tr = np.concatenate([np.asarray(base["sp"]["train"][c][:shots], int) for c in range(len(classes))])
            else:
                pr = prepare(idx, si, shots)
                if pr is None:
                    continue
                tr = np.concatenate([pr["sp"]["train"][c] for c in range(len(classes))])
            eligible[shots].add(st)
            head = Head(feats.shape[1], len(classes), seed=si).fit(feats[tr], labels[tr], seed=si)

            pools = {}
            for name in ("check", "own"):
                ii = pr["pidx"][name]
                pools[name] = (head.predict(feats[ii]), hand[ii], labels[ii], kind[ii])
            chk_streams, own_streams, oth_streams = pr["chk"], pr["own"], pr["oth"]
            Pt = head.predict(Xt)

            # per-frame metrics (same split)
            for test, (P, H, Y, K) in {"own": pools["own"], "others": (Pt, Ht, Yt, Kt)}.items():
                for name, th, gate in FRAME_SETTINGS:
                    if gate and not has_gate:
                        continue
                    frames_rows.append(dict(person=st, shots=shots, test=test, setting=name,
                                            **frame_metrics(P, Y, H, K, none_id, th, gate)))

            later = None
            for name, s in SETTINGS:
                if s["gate"] and not has_gate:
                    continue
                blocked = set()
                if s["check"]:
                    blocked = student_test(pools["check"][0], pools["check"][1], chk_streams, none_id,
                                           len(classes), s["th"], s["k"], s["gate"])
                for test, (P, H, streams) in {"own": (pools["own"][0], pools["own"][1], own_streams),
                                              "others": (Pt, Ht, oth_streams)}.items():
                    fired = run_setting(P, H, streams, none_id, s["th"], s["k"], s["gate"], blocked)
                    r = rates(fired, none_id)
                    extra = {}
                    if test == "own":
                        for kname, sts in pr["pure"].items():
                            fk = run_setting(P, H, {none_id: sts}, none_id, s["th"], s["k"], s["gate"], blocked)
                            extra["false_" + kname] = 1 - fk[none_id][-1] / len(sts)
                    per_person.append(dict(person=st, shots=shots, test=test, setting=name,
                                           blocked=len(blocked), any_false=int(r["false_n"] > 0), **r,
                                           false_relaxed_hand=extra.get("false_relaxed_hand", float("nan")),
                                           false_no_hand=extra.get("false_background", float("nan"))))
                    if test == "own" and name.startswith("D"):
                        # how each movement really does in later use, before any blocking,
                        # judged with the same rule as the student's test
                        later = {}
                        for g in gids:
                            if g not in fired:
                                continue
                            n = sum(fired[g].values())
                            hit = fired[g][g] / n
                            others = [c for c in fired if c != g]
                            intr = sum(fired[c][g] for c in others) / max(1, sum(sum(fired[c].values()) for c in others))
                            later[g] = (hit >= 0.6 and intr <= 0.10, hit, intr)
                    if test == "own" and name.startswith("E") and later is not None:
                        for g, (rel, hit, intr) in later.items():
                            readiness_rows.append(dict(person=st, shots=shots, movement=classes[g],
                                                       blocked=int(g in blocked), reliable_later=int(rel),
                                                       later_hit=round(hit, 4), later_intrusion=round(intr, 4)))
                    if test == "own":
                        for c, cnt in fired.items():
                            if c == none_id:
                                continue
                            n = sum(cnt.values())
                            per_move.append(dict(person=st, shots=shots, setting=name, movement=classes[c],
                                                 correct=cnt[c] / n, wrong=(n - cnt[c] - cnt[-1]) / n,
                                                 missed=cnt[-1] / n, blocked=int(c in blocked)))
        if si % 20 == 0:
            print(f"  person {si + 1}/{len(students)}  {time.time() - t0:.0f} s", flush=True)

    # ------------------------------------------------------------ summaries
    common = eligible[max(shots_list)]
    for r in per_person + frames_rows + per_move:
        r["common_subset"] = int(r["person"] in common)

    def write(path, rows):
        if not rows:
            return
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    tag = ("" if a.features == "image" else "_landmarks") + ("_v3" if a.design == "nested" else "")
    for r in per_person + per_move + frames_rows:
        r["features"] = a.features
    write(OUT / f"bench_per_person{tag}.csv", per_person)
    write(OUT / f"bench_per_movement{tag}.csv", per_move)
    write(OUT / f"bench_frames{tag}.csv", frames_rows)
    write(OUT / f"bench_readiness{tag}.csv", readiness_rows)

    brng = np.random.default_rng(5)
    summ = []
    metrics = ["correct", "wrong", "missed", "false", "false_relaxed_hand", "false_no_hand"]
    for subset in ("all", "common"):
        grp = defaultdict(list)
        for r in per_person:
            if subset == "common" and not r["common_subset"]:
                continue
            grp[(r["shots"], r["test"], r["setting"])].append(r)
        for (shots, test, setting), rs in sorted(grp.items()):
            d = dict(subset=subset, shots=shots, test=test, setting=setting, people=len(rs),
                     any_false_share=round(float(np.mean([r["any_false"] for r in rs])), 3),
                     blocked_mean=round(float(np.mean([r["blocked"] for r in rs])), 2))
            for m in metrics:
                v = np.array([r[m] for r in rs], float); v = v[~np.isnan(v)]
                if len(v) == 0:
                    continue
                d[m + "_median"] = round(float(np.median(v)), 3)
                d[m + "_q1"] = round(float(np.percentile(v, 25)), 3)
                d[m + "_q3"] = round(float(np.percentile(v, 75)), 3)
                d[m + "_mean"] = round(float(v.mean()), 3)
            summ.append(d)
    fgrp = defaultdict(list)
    for r in frames_rows:
        fgrp[(r["shots"], r["test"], r["setting"])].append(r)
    fsum = []
    for (shots, test, setting), rs in sorted(fgrp.items()):
        d = dict(shots=shots, test=test, setting=setting, people=len(rs))
        for m in ("correct", "wrong", "missed", "false_background", "false_relaxed_hand"):
            v = np.array([r[m] for r in rs], float); v = v[~np.isnan(v)]
            d[m + "_median"] = round(float(np.median(v)), 3); d[m + "_mean"] = round(float(v.mean()), 3)
        fsum.append(d)
    write(OUT / f"bench_summary{tag}.csv", summ)
    write(OUT / f"bench_frames_summary{tag}.csv", fsum)

    # paired differences between settings, per person, bootstrap over people
    diffs = []
    idx = {(r["person"], r["shots"], r["test"], r["setting"]): r for r in per_person}
    pairs = [("A model alone", "E + student's test"), ("A model alone", "D + hand detector"),
             ("D + hand detector", "E + student's test"), ("A model alone", "B + confidence 0.70"),
             ("B + confidence 0.70", "E + student's test")]
    for shots in shots_list:
        for test in ("own", "others"):
            for s1, s2 in pairs:
                for m in ["correct", "wrong", "missed", "false"]:
                    x = [idx[(p, shots, test, s2)][m] - idx[(p, shots, test, s1)][m]
                         for p in eligible[shots] if (p, shots, test, s1) in idx and (p, shots, test, s2) in idx]
                    mean, lo, hi = boot_ci(x, brng)
                    diffs.append(dict(shots=shots, test=test, setting_from=s1, setting_to=s2, metric=m,
                                      people=len(x), mean_diff=round(mean, 4), ci95_low=round(lo, 4),
                                      ci95_high=round(hi, 4)))
    write(OUT / f"bench_differences{tag}.csv", diffs)

    print("\nStreams, 20 examples, all eligible people (median / mean, share with any false command):")
    for d in summ:
        if d["subset"] == "all" and d["shots"] == max(shots_list):
            print(f"  {d['test']:<6} {d['setting']:<22} n={d['people']:<4} "
                  f"correct {d['correct_median']:.3f}/{d['correct_mean']:.3f}  wrong {d['wrong_median']:.3f}/{d['wrong_mean']:.3f}  "
                  f"missed {d['missed_median']:.3f}/{d['missed_mean']:.3f}  false {d['false_median']:.3f}/{d['false_mean']:.3f}  "
                  f"any_false {d['any_false_share']:.2f}  blocked {d['blocked_mean']}")
    print(f"\ncommon subset for the 5/10/20 curve: {len(common)} people")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
