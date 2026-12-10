"""Turns a noisy stream of per-frame predictions into deliberate commands."""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_NONE_LABELS = frozenset({"none", "nothing", "background", "idle", "no gesture"})


def norm(label: str) -> str:
    return " ".join(label.strip().lower().split())


@dataclass
class FilterDecision:
    fire: str | None        # label to execute, or None
    reason: str             # why the frame did or did not fire
    run_length: int         # consecutive frames of the current candidate
    onset_time: float | None = None  # time of the first frame of the run that fired


@dataclass(frozen=True)
class LabelRule:
    """Evidence required for one gesture class. Produced by the adaptive
    policy from the pre-flight readiness check, or written by hand."""
    threshold: float
    stable_frames: int
    blocked: bool = False
    why: str = ""


@dataclass
class StabilityFilter:
    """A gesture fires only when it is confident, stable and not too soon.

    threshold     minimum confidence (0-1) for a frame to count
    stable_frames number of consecutive qualifying frames required
    cooldown_s    minimum time between two fired commands
    none_labels   classes that mean "no gesture"; they never fire and reset the run
    rules         optional per-class overrides of threshold and stable_frames;
                  a blocked class never fires
    """

    # same defaults as the Greek Mind+ extension of the lab (70% / 4 frames)
    threshold: float = 0.70
    stable_frames: int = 4
    cooldown_s: float = 1.0  # T.S: should the cooldown be per gesture too? revisit after lab test
    none_labels: frozenset = field(default_factory=lambda: DEFAULT_NONE_LABELS)
    rules: dict = field(default_factory=dict)

    _candidate: str | None = field(default=None, init=False, repr=False)
    _run: int = field(default=0, init=False, repr=False)
    _onset: float | None = field(default=None, init=False, repr=False)
    _last_fire: float = field(default=float("-inf"), init=False, repr=False)

    def __post_init__(self):
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if self.stable_frames < 1:
            raise ValueError("stable_frames must be at least 1")
        self.none_labels = frozenset(norm(s) for s in self.none_labels)
        self.rules = {norm(k): v for k, v in self.rules.items()}

    def rule_for(self, label: str) -> LabelRule:
        return self.rules.get(norm(label)) or LabelRule(self.threshold, self.stable_frames)

    def reset(self) -> None:
        # forget the current gesture run (but NOT the time of the last command)
        self._candidate, self._run, self._onset = None, 0, None

    def update(self, label: str, confidence: float, t: float,
               hand_present: bool | None = None) -> FilterDecision:
        """hand_present comes from an independent hand detector: False means
        the student's model named a gesture while no hand was in view."""
        key = norm(label)
        if key in self.none_labels:
            self.reset()
            return FilterDecision(None, "none_class", 0)
        rule = self.rule_for(label)
        if rule.blocked:
            self.reset()
            return FilterDecision(None, "blocked_class", 0)
        if confidence < rule.threshold:
            self.reset()
            return FilterDecision(None, "low_confidence", 0)
        if hand_present is False:
            # the model says gesture but the hand detector sees no hand -> do not count it
            self.reset()
            return FilterDecision(None, "no_hand", 0)
        # NB: hand_present None means "no opinion" (gate off), not "no hand"
        if key == self._candidate:
            self._run += 1
        else:
            self._candidate, self._run, self._onset = key, 1, t
        if self._run < rule.stable_frames:
            return FilterDecision(None, "not_stable_yet", self._run)
        if t - self._last_fire < self.cooldown_s:
            # T.S: during cooldown the run keeps growing, so the gesture fires right
            # after the cooldown ends if the kid keeps holding it. I think this is
            # what we want, but not 100% sure, test it with a real kid holding the gestur
            return FilterDecision(None, "cooldown", self._run)
        onset = self._onset
        self._last_fire = t
        self.reset()
        return FilterDecision(label, "fired", rule.stable_frames, onset)
