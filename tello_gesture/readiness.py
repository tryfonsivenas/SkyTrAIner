"""Readiness check judged the way the drone decides.

The student shows each movement for a few seconds. We do not score single
frames (that was far too strict, it blocked almost everything in the
evaluation). Instead the recorded frames are replayed as many short camera
streams through the same rule the Fly step uses: confidence above the
threshold, the same movement for k frames in a row, a hand in view. For each
movement we count how often the right command is sent, and how often it is
sent by mistake while the student shows something else.

A movement is blocked if the right command comes in less than 60% of the
streams, or if it is sent by mistake in more than 10%.
Same numbers as evaluation/run_streams.py, keep them in sync.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

MIN_HIT = 0.60
MAX_INTRUSION = 0.10
STREAM_FRAMES = 30      # 2 s at 15 fps
N_STREAMS = 60


def make_stream(n_items, rng, frames=STREAM_FRAMES):
    """Indices into n_items frames, in blocks of 1-5 repeats (camera frames look
    like their neighbours)."""
    out = []
    while len(out) < frames:
        out += [int(rng.integers(n_items))] * int(rng.integers(1, 6))
    return out[:frames]


def first_command(frames, threshold, k, use_gate, none_label):
    """frames: list of (label, conf, hand). Returns the first label that would be
    sent as a command, or None."""
    cand, run = None, 0
    for label, conf, hand in frames:
        if label == none_label or conf < threshold or (use_gate and hand is False):
            cand, run = None, 0
            continue
        run = run + 1 if label == cand else 1
        cand = label
        if run >= k:
            return label
    return None


def check(shown, threshold=0.7, k=4, use_gate=True, none_label="nothing", seed=0):
    """shown: movement -> list of (label, conf, hand) recorded while it was shown.

    Returns {movement: (status, most_common_mistake)} with status ok / weak / missed
    and the set of blocked movements. 'none_label' gets status too: if
    commands come out while the student shows nothing, that is reported."""
    rng = np.random.default_rng(seed)
    sent = defaultdict(Counter)      # shown -> fired -> count
    for g, frames in shown.items():
        if not frames:
            continue
        for _ in range(N_STREAMS):
            st = [frames[i] for i in make_stream(len(frames), rng)]
            sent[g][first_command(st, threshold, k, use_gate, none_label)] += 1

    result, blocked = {}, set()
    for g in shown:
        if g == none_label:
            false = 1 - sent[g][None] / N_STREAMS if sent[g] else 1.0
            result[g] = ("ok", "") if false <= MAX_INTRUSION else ("weak", "")
            continue
        hit = sent[g][g] / N_STREAMS if sent[g] else 0.0
        others = [o for o in sent if o != g]
        intr = sum(sent[o][g] for o in others) / max(1, N_STREAMS * len(others))
        mistakes = Counter({f: c for f, c in sent[g].items() if f not in (g, None)})
        top = mistakes.most_common(1)[0][0] if mistakes else ""
        if hit >= MIN_HIT:
            # sent fine, but also sent when the student shows something else:
            # name that other movement so the card says what it is mixed up with
            stolen = Counter({o: sent[o][g] for o in others if sent[o][g]})
            top = stolen.most_common(1)[0][0] if stolen else top
        if hit >= MIN_HIT and intr <= MAX_INTRUSION:
            result[g] = ("ok", "")
        else:
            blocked.add(g)
            result[g] = ("weak", top) if top else ("missed", "")
    return result, blocked
