"""Readiness check, hand gate, adaptive policy, offline evaluation, report."""

import numpy as np
import pytest

from tello_gesture import (Action, CsvLogger, DryRunDrone, GestureController, GestureMap,
                           HandGate, LabelRule, StabilityFilter, build_report, check_model,
                           derive_rules)
from tello_gesture.evaluate import read_frames, resimulate, sweep
from tello_gesture.preflight import ModelReport

from test_core import Clock, ScriptedModel, frames


class ListModel:
    """Predicts from a queue; labels fixed."""
    labels = ["Fist", "Palm", "None"]
    def __init__(self, queue):
        self.queue = list(queue)
    def predict(self, frame):
        label, conf = self.queue.pop(0)
        return label, conf, np.array([conf])


class FakeGate(HandGate):
    name = "fake"
    def __init__(self, answers):
        self.answers = list(answers)
    def hand_present(self, frame):
        return self.answers.pop(0)


def make_report():
    # Fist: 18/20 right, 2 read as Palm (conf .75, .88). Palm: 10/20 right, 10 read as Fist.
    # None: all right.
    q = ([("Fist", 0.95)] * 18 + [("Palm", 0.75), ("Palm", 0.88)]
         + [("Palm", 0.9)] * 10 + [("Fist", 0.72)] * 10
         + [("None", 0.99)] * 20)
    shots = {"Fist": frames(20), "Palm": frames(20), "None": frames(20)}
    return check_model(ListModel(q), shots)


# ---------- readiness check ----------

def test_report_metrics_and_pass_fail():
    r = make_report()
    assert r.recall("Fist") == pytest.approx(0.9)
    assert r.precision("Fist") == pytest.approx(18 / 28)
    assert r.recall("Palm") == pytest.approx(0.5)
    assert not r.passed("Palm") and not r.passed("Fist")   # Fist precision 64% < 80%
    assert r.passed("None")
    assert r.confusions()[0][:2] == ("Palm", "Fist")
    assert not r.ready()
    assert "RETRAIN" in r.summary() and "NOT READY" in r.summary()


def test_report_json_roundtrip(tmp_path):
    r = make_report()
    r.to_json(tmp_path / "r.json")
    r2 = ModelReport.from_json(tmp_path / "r.json")
    assert r2.recall("Fist") == r.recall("Fist") and r2.labels == r.labels


def test_check_model_matches_class_names_loosely():
    r = check_model(ListModel([("Fist", 0.9)] * 5), {"  fist ": frames(5)})
    assert r.recall("Fist") == 1.0


def test_hand_rate_from_gate():
    r = check_model(ListModel([("Fist", 0.9)] * 4), {"Fist": frames(4)},
                    gate=FakeGate([True, False, False, False]))
    assert r.hand_rate["Fist"] == 0.25
    assert "something else" in r.summary()


# ---------- adaptive policy ----------

def good_report():
    q = ([("Fist", 0.95)] * 19 + [("Palm", 0.74)] + [("Palm", 0.9)] * 20 + [("None", 0.99)] * 20)
    return check_model(ListModel(q), {"Fist": frames(20), "Palm": frames(20), "None": frames(20)})


def test_policy_blocks_failed_and_unchecked_gestures():
    rules = derive_rules(make_report(), GestureMap.parse("Fist=forward, Palm=back, Wave=up"))
    assert rules["palm"].blocked and rules["fist"].blocked and rules["wave"].blocked
    assert "not checked" in rules["wave"].why


def test_policy_risk_and_confusion_raise_evidence():
    r = good_report()                       # Palm precision 20/21, wrong-as-Palm conf 0.74
    rules = derive_rules(r, GestureMap.parse("Fist=rotate_cw, Palm=forward"), 0.70, 4)
    assert not rules["fist"].blocked and rules["fist"].stable_frames == 4      # risk 0, precision 1
    assert rules["fist"].threshold == 0.70
    assert rules["palm"].stable_frames == 4 + 2 + 1                             # risk 2 + 5% precision loss
    assert rules["palm"].threshold == pytest.approx(0.76)


def test_filter_uses_per_label_rules():
    f = StabilityFilter(stable_frames=2, cooldown_s=0,
                        rules={"Fist": LabelRule(0.9, 3), "Palm": LabelRule(0.7, 2, blocked=True)})
    assert f.update("Fist", 0.85, 0).reason == "low_confidence"
    out = [f.update("Fist", 0.95, t).fire for t in range(3)]
    assert out == [None, None, "Fist"]
    assert f.update("Palm", 0.99, 5).reason == "blocked_class"


# ---------- hand gate ----------

def test_gate_stops_gesture_without_hand():
    f = StabilityFilter(stable_frames=2, cooldown_s=0)
    assert f.update("Fist", 0.95, 0, hand_present=False).reason == "no_hand"
    f.update("Fist", 0.95, 1, hand_present=True)
    assert f.update("Fist", 0.95, 2, hand_present=True).fire == "Fist"


def test_controller_with_gate_logs_disagreement(tmp_path):
    gm = GestureMap.parse("Fist=forward")
    drone = DryRunDrone()
    path = tmp_path / "s.csv"
    with CsvLogger(path) as log:
        ctl = GestureController(ScriptedModel([("Fist", 0.95)] * 6), drone, gm,
                                StabilityFilter(stable_frames=2, cooldown_s=0), logger=log,
                                gate=FakeGate([False] * 6), show=False, clock=Clock())
        ctl.safety.pose.airborne, ctl.safety.pose.z = True, 80
        ctl.run(frames(6))
    assert Action.FORWARD not in [c.action for c in drone.history]
    text = path.read_text()
    assert text.count("no_hand") == 6
    assert (tmp_path / "s_frames").exists()


# ---------- offline evaluation ----------

def session_log(tmp_path, script, gate_answers=None):
    gm = GestureMap.parse("Fist=forward, Palm=back")
    path = tmp_path / "log.csv"
    with CsvLogger(path, save_images=False) as log:
        ctl = GestureController(ScriptedModel(script), DryRunDrone(), gm,
                                StabilityFilter(threshold=0.0, stable_frames=1, cooldown_s=0),
                                logger=log, gate=FakeGate(gate_answers) if gate_answers else None,
                                show=False, clock=Clock())
        ctl.run(frames(len(script)))
    return path


def test_resimulate_counts_commands_under_other_settings(tmp_path):
    script = [("Fist", 0.95)] * 4 + [("None", 0.9)] * 2 + [("Palm", 0.6)] * 4
    fr = read_frames(session_log(tmp_path, script))
    assert len(fr) == 10
    strict = resimulate(fr, StabilityFilter(0.7, 4, 0))
    assert strict["count"] == 1 and strict["by_label"] == {"Fist": 1}
    loose = resimulate(fr, StabilityFilter(0.5, 2, 0))
    assert loose["by_label"] == {"Fist": 2, "Palm": 2}
    assert strict["mean_delay_s"] > 0


def test_sweep_compares_gate_on_and_off(tmp_path):
    script = [("Fist", 0.95)] * 8
    fr = read_frames(session_log(tmp_path, script, gate_answers=[False] * 8))
    rows = sweep(fr, thresholds=(0.7,), stable_frames=(4,), cooldown_s=0)
    by_gate = {r["gate"]: r["commands"] for r in rows}
    assert by_gate == {False: 2, True: 0}


# ---------- report ----------

def test_report_html(tmp_path):
    gm = GestureMap.parse("Fist=up:150")
    path = tmp_path / "s.csv"
    with CsvLogger(path) as log:
        ctl = GestureController(ScriptedModel([("Fist", 0.95)] * 4), DryRunDrone(), gm,
                                StabilityFilter(stable_frames=2, cooldown_s=0), logger=log,
                                show=False, clock=Clock())
        ctl.safety.pose.airborne, ctl.safety.pose.z = True, 80
        ctl.run(frames(4))
    out = build_report(path)
    page = out.read_text()
    assert "above the ceiling" in page and "data:image/jpeg;base64" in page and "<svg" in page


def test_readiness_streams():
    # T.S: same rule as evaluation/run_streams.py
    from tello_gesture.readiness import check
    good = {"up": [("up", 0.9, True)] * 40, "down": [("down", 0.9, True)] * 40,
            "nothing": [("nothing", 0.9, True)] * 40}
    res, blocked = check(good, none_label="nothing")
    assert not blocked and all(s == "ok" for s, _ in res.values())
    mixed = dict(good, down=[("up", 0.9, True)] * 40)      # "down" is always read as "up"
    res, blocked = check(mixed, none_label="nothing")
    assert blocked == {"up", "down"} and res["down"] == ("weak", "up")
