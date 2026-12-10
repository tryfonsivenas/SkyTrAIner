import io
import zipfile

import numpy as np
import pytest

from tello_gesture import (Action, Command, CsvLogger, DryRunDrone, GestureController,
                           GestureMap, SafetyEnvelope, StabilityFilter)
from tello_gesture import model as model_mod


# ---------- helpers ----------

class ScriptedModel:
    """Returns a scripted (label, confidence) per frame."""
    def __init__(self, script):
        self.script = list(script)
        self.labels = sorted({l for l, _ in script})
    def predict(self, frame):
        label, conf = self.script.pop(0)
        return label, conf, np.array([conf])


class Clock:
    def __init__(self, step=0.1):
        self.t, self.step = 0.0, step
    def __call__(self):
        self.t += self.step
        return self.t


def frames(n):
    return (np.zeros((48, 64, 3), np.uint8) for _ in range(n))


def run(script, gestures, keys=None, **kw):
    drone = DryRunDrone()
    ctl = GestureController(ScriptedModel(script), drone, gestures, show=False, clock=Clock(), **kw)
    ctl.safety.pose.airborne = True
    ctl.safety.pose.z = 80
    reason = ctl.run(frames(len(script)), keys=keys)
    return drone, ctl, reason


# ---------- commands ----------

def test_command_limits():
    Command(Action.FORWARD, 20)
    with pytest.raises(ValueError):
        Command(Action.FORWARD, 10)
    with pytest.raises(ValueError):
        Command(Action.ROTATE_CW, 400)


def test_map_parse_is_case_and_space_insensitive():
    gm = GestureMap.parse("Fist=forward:40,  Thumb  up=up")
    assert gm.get("fist") == Command(Action.FORWARD, 40)
    assert gm.get("thumb up") == Command(Action.UP, 30)
    assert gm.get("palm") is None


# ---------- stability filter ----------

def test_filter_needs_stable_frames():
    f = StabilityFilter(threshold=0.7, stable_frames=3, cooldown_s=0)
    out = [f.update("Fist", 0.9, t).fire for t in range(3)]
    assert out == [None, None, "Fist"]


def test_filter_low_confidence_and_none_reset_run():
    f = StabilityFilter(threshold=0.7, stable_frames=3, cooldown_s=0)
    f.update("Fist", 0.9, 0); f.update("Fist", 0.9, 1)
    assert f.update("Fist", 0.5, 2).reason == "low_confidence"
    assert f.update("Fist", 0.9, 3).run_length == 1
    f.update("Fist", 0.9, 4)
    assert f.update("None", 0.99, 5).reason == "none_class"
    assert f.update("Fist", 0.9, 6).run_length == 1


def test_filter_switching_class_restarts_run():
    f = StabilityFilter(stable_frames=2, cooldown_s=0)
    f.update("Fist", 0.9, 0)
    d = f.update("Palm", 0.9, 1)
    assert d.fire is None and d.run_length == 1


def test_filter_cooldown_and_onset():
    f = StabilityFilter(stable_frames=2, cooldown_s=5)
    f.update("Fist", 0.9, 10.0)
    d = f.update("Fist", 0.9, 10.1)
    assert d.fire == "Fist" and d.onset_time == 10.0
    f.update("Fist", 0.9, 11); d = f.update("Fist", 0.9, 12)
    assert d.reason == "cooldown"


# ---------- safety envelope ----------

def test_safety_blocks_before_takeoff_and_allows_takeoff():
    s = SafetyEnvelope()
    assert not s.check(Command(Action.FORWARD, 30)).allowed
    assert s.check(Command(Action.TAKEOFF)).allowed


def test_safety_ceiling_floor_box():
    s = SafetyEnvelope(half_width_cm=100, max_height_cm=150, min_height_cm=30)
    s.apply(Command(Action.TAKEOFF))
    assert not s.check(Command(Action.UP, 80)).allowed          # 160 > 150
    assert s.check(Command(Action.UP, 50)).allowed
    assert not s.check(Command(Action.DOWN, 60)).allowed        # 20 < 30
    s.apply(Command(Action.FORWARD, 90))
    assert not s.check(Command(Action.FORWARD, 20)).allowed     # 110 > 100


def test_safety_tracks_rotation():
    s = SafetyEnvelope(half_width_cm=100)
    s.apply(Command(Action.TAKEOFF))
    s.apply(Command(Action.FORWARD, 90))
    s.apply(Command(Action.ROTATE_CW, 180))   # now facing back
    assert s.check(Command(Action.FORWARD, 50)).allowed
    assert abs(s.pose.x - 90) < 1e-6


def test_low_battery_only_land():
    s = SafetyEnvelope(min_battery=20)
    s.apply(Command(Action.TAKEOFF))
    assert not s.check(Command(Action.UP, 20), battery=10).allowed
    assert s.check(Command(Action.LAND), battery=10).allowed


# ---------- controller ----------

def test_controller_fires_once_per_stable_gesture_and_lands_on_exit():
    gm = GestureMap.parse("Fist=forward:30")
    script = [("Fist", 0.95)] * 4 + [("None", 0.9)] * 3
    drone, ctl, reason = run(script, gm, stability=StabilityFilter(stable_frames=4, cooldown_s=0))
    assert [c.action for c in drone.history] == [Action.FORWARD, Action.LAND]
    assert reason == "frames_ended"


def test_controller_ignores_flicker():
    gm = GestureMap.parse("Fist=forward, Palm=back")
    script = [("Fist", 0.9), ("Palm", 0.9)] * 5
    drone, _, _ = run(script, gm)
    assert [c.action for c in drone.history] == [Action.LAND]


def test_controller_unmapped_class_does_nothing():
    gm = GestureMap.parse("Fist=forward")
    drone, _, _ = run([("Wave", 0.99)] * 6, gm, stability=StabilityFilter(stable_frames=2, cooldown_s=0))
    assert [c.action for c in drone.history] == [Action.LAND]


def test_controller_safety_blocks_ceiling():
    gm = GestureMap.parse("Up=up:100")
    drone, _, _ = run([("Up", 0.99)] * 4, gm,
                      stability=StabilityFilter(stable_frames=2, cooldown_s=0),
                      safety=SafetyEnvelope(max_height_cm=150))
    assert Action.UP not in [c.action for c in drone.history]


def test_escape_triggers_emergency_without_landing():
    gm = GestureMap.parse("Fist=forward")
    keys = iter([-1, 27])
    drone, ctl, reason = run([("None", 0.9)] * 5, gm, keys=lambda: next(keys))
    assert reason == "emergency" and drone.emergency_called
    assert Action.LAND not in [c.action for c in drone.history]


def test_csv_log_has_frames_and_events(tmp_path):
    gm = GestureMap.parse("Fist=forward")
    path = tmp_path / "s.csv"
    with CsvLogger(path) as log:
        run([("Fist", 0.95)] * 4, gm, logger=log, stability=StabilityFilter(stable_frames=4, cooldown_s=0))
    text = path.read_text().splitlines()
    assert text[0].startswith("time,frame,label")
    assert any("forward 30" in l and ",ok," in l for l in text)
    assert any("land" in l for l in text)


# ---------- model loading ----------

def test_parse_labels():
    assert model_mod.parse_labels("0 Fist\n1 Thumb up\n\n") == ["Fist", "Thumb up"]


def _tm_zip(tmp_path, name="model_unquant.tflite"):
    p = tmp_path / "converted_tflite.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(name, b"fake")
        z.writestr("labels.txt", "0 Fist\n1 None\n")
        z.writestr("__MACOSX/._labels.txt", "junk")
    return p


def test_read_export_zip(tmp_path):
    data, labels = model_mod._read_export(_tm_zip(tmp_path))
    assert data == b"fake" and "Fist" in labels


def test_read_export_rejects_missing_labels(tmp_path):
    p = tmp_path / "x.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("model.tflite", b"x")
    with pytest.raises(ValueError):
        model_mod._read_export(p)


def test_preprocess_float_and_uint8():
    frame = np.full((480, 640, 3), 255, np.uint8)
    x = model_mod.preprocess(frame, 224, 224, np.float32)
    assert x.shape == (1, 224, 224, 3) and np.allclose(x, 1.0)
    q = model_mod.preprocess(frame, 224, 224, np.uint8)
    assert q.dtype == np.uint8 and q.max() == 255


# ---------- real TFLite inference (tiny models in the Teachable Machine export layout) ----------

import pathlib
FIX = pathlib.Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("name", ["converted_tflite.zip", "converted_tflite_quantized.zip"])
def test_gesture_model_runs_tflite(name):
    m = model_mod.GestureModel(FIX / name)
    assert m.labels == ["Fist", "Palm", "None"]
    label, conf, probs = m.predict(np.random.randint(0, 255, (480, 640, 3), np.uint8))
    assert label in m.labels and 0 <= conf <= 1
    assert abs(float(probs.sum()) - 1) < 0.05


def test_old_image_model_is_refused(tmp_path):
    """A model saved by 0.2 (1280 image features) must not load into the keypoint app."""
    import numpy as np
    import pytest
    from tello_gesture.learner import StudentModel
    x = np.random.default_rng(0).standard_normal((20, 1280)).astype(np.float32)
    m = StudentModel.train(None, {"up": x[:10], "nothing": x[10:]})
    m.save(tmp_path / "m.npz")
    with pytest.raises(ValueError):
        StudentModel.load(None, tmp_path / "m.npz", n_in=42)
    k = np.random.default_rng(1).standard_normal((20, 42)).astype(np.float32)
    StudentModel.train(None, {"up": k[:10], "nothing": k[10:]}).save(tmp_path / "k.npz")
    assert StudentModel.load(None, tmp_path / "k.npz", n_in=42).labels == ["up", "nothing"]
