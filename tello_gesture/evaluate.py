"""Offline evaluation from session logs.

A session log holds the model's prediction, its confidence and the hand
gate's answer for every camera frame. Because the filter is deterministic,
the same frames can be passed through it again with other settings, so one
recording gives the result for every setting without flying again.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .stability import StabilityFilter


def read_frames(path: str | Path) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["frame"] == "":
                continue
            rows.append({"time": float(r["time"]), "label": r["label"],
                         "confidence": float(r["confidence"]),
                         "hand": None if r.get("hand", "") == "" else bool(int(r["hand"]))})
    return rows


def resimulate(frames: list[dict], stability: StabilityFilter, use_gate: bool = True) -> dict:
    """Commands that would have fired with this filter on these frames."""
    # TODO T.S: when we have the labelled videos (which gesture was really shown when),
    # add correct / wrong / missed per interval here. Right now it only counts commands.
    stability.reset()
    stability._last_fire = float("-inf")
    fired, reasons = [], Counter()
    for fr in frames:
        d = stability.update(fr["label"], fr["confidence"], fr["time"],
                             hand_present=fr["hand"] if use_gate else None)
        reasons[d.reason] += 1
        if d.fire:
            fired.append({"time": fr["time"], "label": d.fire, "delay": fr["time"] - d.onset_time})
    duration = frames[-1]["time"] - frames[0]["time"] if len(frames) > 1 else 0.0
    return {"fired": fired, "count": len(fired), "by_label": dict(Counter(f["label"] for f in fired)),
            "reasons": dict(reasons), "duration_s": duration,
            "per_minute": 60 * len(fired) / duration if duration else 0.0,
            "mean_delay_s": sum(f["delay"] for f in fired) / len(fired) if fired else None}


def sweep(frames: list[dict], thresholds=(0.5, 0.6, 0.7, 0.8, 0.9), stable_frames=(1, 2, 4, 6, 8),
          cooldown_s: float = 1.0, rules: dict | None = None) -> list[dict]:
    """Grid of fixed settings, each with and without the hand gate, plus the
    adaptive rules if given."""
    has_gate = any(f["hand"] is not None for f in frames)
    out = []
    for th in thresholds:
        for n in stable_frames:
            for gate in ((False, True) if has_gate else (False,)):
                r = resimulate(frames, StabilityFilter(th, n, cooldown_s), use_gate=gate)
                out.append({"setting": f"fixed {th:.0%}/{n}", "gate": gate, **_short(r)})
    if rules:
        for gate in ((False, True) if has_gate else (False,)):
            r = resimulate(frames, StabilityFilter(cooldown_s=cooldown_s, rules=rules), use_gate=gate)
            out.append({"setting": "adaptive", "gate": gate, **_short(r)})
    return out


def _short(r: dict) -> dict:
    return {"commands": r["count"], "per_minute": round(r["per_minute"], 2),
            "mean_delay_s": None if r["mean_delay_s"] is None else round(r["mean_delay_s"], 3),
            "by_label": r["by_label"]}
