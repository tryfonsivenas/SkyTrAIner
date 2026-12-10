"""Lab session: a scripted sequence for the technical evaluation with a real
camera (and, if connected, a real Tello). The person follows the prompts on
screen; every frame is logged with what was asked ("expected"), so
evaluation/analyze_lab.py can compute time to the right command, wrong
commands and commands per minute while no command was asked for.

Phases, repeated for `rounds` rounds in a shuffled order:
  get_ready  2 s   (transition, not scored)
  show       4 s   one taught movement, held
  relaxed    5 s   hand visible but relaxed, no gesture  -> expected "nothing"
  away       5 s   hand out of the picture               -> expected "nothing"
T.S: 3 rounds x 4 moves is about 4 minutes. Enough for the paper? decide after the first session
"""

from __future__ import annotations

import random

SHOW_S, READY_S, RELAXED_S, AWAY_S = 4.0, 2.0, 5.0, 5.0


def build_script(moves, rounds=3, seed=0, nothing="nothing"):
    rng = random.Random(seed)
    steps = []
    for r in range(rounds):
        order = list(moves)
        rng.shuffle(order)
        for i, m in enumerate(order):
            steps.append(("get_ready", m, READY_S))
            steps.append(("show", m, SHOW_S))
            if i % 2 == 1:
                steps.append(("relaxed", nothing, RELAXED_S))
                steps.append(("away", nothing, AWAY_S))
        steps.append(("relaxed", nothing, RELAXED_S))
        steps.append(("away", nothing, AWAY_S))
    return steps


class LabSession:
    def __init__(self, moves, rounds=3, seed=0, nothing="nothing"):
        self.steps = build_script(moves, rounds, seed, nothing)
        self.i = 0
        self.t0 = None

    def current(self, now):
        """(phase, expected, seconds left) or None when finished."""
        if self.t0 is None:
            self.t0 = now
        while self.i < len(self.steps):
            phase, exp, dur = self.steps[self.i]
            left = dur - (now - self.t0)
            if left > 0:
                return phase, exp, left
            self.i += 1
            self.t0 = now
        return None
