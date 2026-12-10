"""SkyTrAIner command line (the library is still called tello_gesture inside).

  check   pre-flight readiness check of the student's model
  fly     gesture control (add --dry-run to rehearse without a drone)
  report  build the 'why did the drone do that?' page from a session log
  sweep   re-run a session log through other filter settings
"""

from __future__ import annotations

import argparse
import json

from .commands import GestureMap
from .controller import GestureController, camera_frames
from .drone import DryRunDrone, TelloDrone
from .handgate import HandGate, MediaPipeHandGate
from .logger import CsvLogger
from .model import GestureModel
from .safety import SafetyEnvelope
from .stability import StabilityFilter

EXAMPLE_MAP = ("Fist=forward:30, Palm=back:30, Thumb up=up:30, Thumb down=down:30, "
               "Thumb right=rotate_cw:45, Thumb left=rotate_ccw:45")


def _gate(a) -> HandGate:
    return MediaPipeHandGate(a.hand_model) if a.gate else HandGate()


def _common(p):
    p.add_argument("--model", required=True, help="Teachable Machine TFLite zip or folder")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--gate", action="store_true", help="use the independent hand-presence gate")
    p.add_argument("--hand-model", default=None, help="path to hand_landmarker.task (downloaded if omitted)")
    p.add_argument("--no-window", action="store_true")


def cmd_check(a) -> None:
    from .preflight import check_model, record_live
    model = GestureModel(a.model)
    print("Show each gesture when asked:", ", ".join(model.labels))
    shots = record_live(model.labels, camera_frames(a.camera), a.seconds, show=not a.no_window)
    report = check_model(model, shots, gate=_gate(a), mirror=not a.no_mirror,
                         min_recall=a.min_recall, min_precision=a.min_precision)
    print(report.summary())
    report.to_json(a.out)
    print("Saved:", a.out)


def cmd_fly(a) -> None:
    model = GestureModel(a.model)
    gestures = GestureMap.parse(a.map)
    known = {" ".join(l.lower().split()) for l in model.labels}
    missing = [g for g in gestures.labels() if g not in known]
    print("Classes in model:", ", ".join(model.labels))
    if missing:
        print("Warning: mapped gestures not found in the model:", ", ".join(missing))

    rules = {}
    if a.readiness:
        from .policy import derive_rules, describe
        from .preflight import ModelReport
        report = ModelReport.from_json(a.readiness)
        if not report.ready() and not a.dry_run:
            raise SystemExit("The model did not pass the readiness check. Retrain it, "
                             "run 'check' again, or rehearse with --dry-run.")
        rules = derive_rules(report, gestures, a.threshold, a.frames)
        print(describe(rules))
    elif not a.dry_run and not a.skip_check:
        raise SystemExit("Run 'check' first and pass its file with --readiness "
                         "(or use --skip-check to fly with fixed settings).")

    drone = DryRunDrone() if a.dry_run else TelloDrone(host=a.host)
    drone.connect()
    with CsvLogger(a.log) as log:
        ctl = GestureController(
            model, drone, gestures,
            StabilityFilter(a.threshold, a.frames, a.cooldown, rules=rules),
            SafetyEnvelope(half_width_cm=a.box, max_height_cm=a.ceiling),
            log, gate=_gate(a), mirror=not a.no_mirror, show=not a.no_window)
        reason = ctl.run(camera_frames(a.video if a.video else a.camera), max_seconds=a.seconds)
        print(f"Stopped: {reason}. Log: {log.path}")
    drone.close()
    from .report import build_report
    print("Report:", build_report(log.path))


def cmd_report(a) -> None:
    from .report import build_report
    print("Report:", build_report(a.log, a.out))


def cmd_sweep(a) -> None:
    from .evaluate import read_frames, sweep
    rules = None
    if a.readiness and a.map:
        from .policy import derive_rules
        from .preflight import ModelReport
        rules = derive_rules(ModelReport.from_json(a.readiness), GestureMap.parse(a.map))
    rows = sweep(read_frames(a.log), rules=rules, cooldown_s=a.cooldown)
    if a.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"{'setting':<16}{'gate':<6}{'commands':>9}{'per min':>9}{'delay s':>9}  by gesture")
    for r in rows:
        d = "-" if r["mean_delay_s"] is None else f"{r['mean_delay_s']:.2f}"
        print(f"{r['setting']:<16}{'on' if r['gate'] else 'off':<6}{r['commands']:>9}"
              f"{r['per_minute']:>9.2f}{d:>9}  {r['by_label']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="tello_gesture", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="pre-flight readiness check")
    _common(c)
    c.add_argument("--seconds", type=float, default=3.0, help="seconds per gesture")
    c.add_argument("--min-recall", type=float, default=0.80)
    c.add_argument("--min-precision", type=float, default=0.80)
    c.add_argument("--out", default="readiness.json")
    c.set_defaults(fn=cmd_check)

    f = sub.add_parser("fly", help="gesture control")
    _common(f)
    f.add_argument("--map", default=EXAMPLE_MAP, help="gesture=action[:amount], ...")
    f.add_argument("--readiness", default=None, help="readiness.json from 'check' (enables adaptive rules)")
    f.add_argument("--skip-check", action="store_true", help="fly with fixed settings, no readiness file")
    f.add_argument("--dry-run", action="store_true", help="do not fly, only recognise and log")
    f.add_argument("--host", default="192.168.10.1")
    f.add_argument("--video", default=None, help="replay a recorded video instead of the camera")
    f.add_argument("--threshold", type=float, default=0.70)
    f.add_argument("--frames", type=int, default=4, help="stable frames required")
    f.add_argument("--cooldown", type=float, default=1.0)
    f.add_argument("--box", type=float, default=200, help="half width of the safety box in cm")
    f.add_argument("--ceiling", type=float, default=180)
    f.add_argument("--log", default=None)
    f.add_argument("--seconds", type=float, default=None)
    f.set_defaults(fn=cmd_fly)

    r = sub.add_parser("report", help="build the session report")
    r.add_argument("log")
    r.add_argument("--out", default=None)
    r.set_defaults(fn=cmd_report)

    s = sub.add_parser("sweep", help="re-run a log through other settings")
    s.add_argument("log")
    s.add_argument("--readiness", default=None)
    s.add_argument("--map", default=None)
    s.add_argument("--cooldown", type=float, default=1.0)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_sweep)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
