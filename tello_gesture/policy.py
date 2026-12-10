"""Adaptive evidence policy.

Instead of one threshold and one frame count for every gesture, each gesture
gets its own, derived from two things: how well the student's model
recognised it in the readiness check, and how risky the mapped drone action
is. The rules are deliberately simple so that they can be explained to a
student in one sentence each.
"""

from __future__ import annotations

import math

import numpy as np

from .commands import Action, GestureMap
from .preflight import ModelReport
from .stability import LabelRule, norm

# 0 = harmless in place, 1 = moves away from or sideways to the pilot,
# 2 = moves towards people or towards the ceiling
# T.S: these levels are my own judgement, revisit before the paper.
# maybe "down" shoud be 0 (it is going away from people)?
RISK = {
    Action.HOVER: 0, Action.LAND: 0, Action.ROTATE_CW: 0, Action.ROTATE_CCW: 0,
    Action.BACK: 1, Action.LEFT: 1, Action.RIGHT: 1, Action.DOWN: 1,
    Action.FORWARD: 2, Action.UP: 2, Action.TAKEOFF: 2,
}

MAX_THRESHOLD = 0.95     # above this almost nothing passes, the drone never moves
MAX_EXTRA_FRAMES = 6     # T.S: arbitrary, ~0.5 s at 15 fps. Revisit with real fps of the lab laptops


def derive_rules(report: ModelReport, gestures: GestureMap, base_threshold: float = 0.70,
                 base_frames: int = 4) -> dict[str, LabelRule]:
    """One LabelRule per mapped gesture.

    blocked    the gesture failed the readiness check, or was never checked
    threshold  at least base_threshold, raised just above the confidence the
               model showed when it named this gesture wrongly (95th percentile)
    frames     base_frames + risk of the action (0 to 2)
               + one frame for every 10 points of precision lost
    """
    by_norm = {norm(l): l for l in report.labels}
    rules: dict[str, LabelRule] = {}
    for key in gestures.labels():
        label = by_norm.get(key)
        cmd = gestures.get(key)
        if label is None or not report.shown(label):
            rules[key] = LabelRule(base_threshold, base_frames, blocked=True, why="not checked before flight")
            continue
        if not report.passed(label):
            r, p = report.recall(label), report.precision(label)
            rules[key] = LabelRule(base_threshold, base_frames, blocked=True,
                                   why=f"failed readiness check (recall {_pct(r)}, precision {_pct(p)})")
            continue
        wrong = report.wrong_confidences.get(label, [])
        threshold = base_threshold
        if wrong:
            threshold = max(base_threshold, min(MAX_THRESHOLD, float(np.percentile(wrong, 95)) + 0.02))
        risk = RISK[cmd.action]
        # one extra frame for every 10 points of precision lost
        # (the round() is for float noise: 1-0.7 gives 0.30000000000000004 and
        #  without it ceil() makes it 4 frames instead of 3. Took me a while to find)
        penalty = math.ceil(round((1.0 - report.precision(label)) * 10, 6))
        extra = min(MAX_EXTRA_FRAMES, risk + penalty)
        rules[key] = LabelRule(round(threshold, 3), base_frames + extra,
                               why=f"risk {risk}, precision {_pct(report.precision(label))}")
    return rules


def _pct(v) -> str:
    return "-" if v is None else f"{v:.0%}"


def describe(rules: dict[str, LabelRule]) -> str:
    lines = []
    for label, r in rules.items():
        if r.blocked:
            lines.append(f"{label:<18} BLOCKED  ({r.why})")
        else:
            lines.append(f"{label:<18} confidence >= {r.threshold:.0%} for {r.stable_frames} frames  ({r.why})")
    return "\n".join(lines)
