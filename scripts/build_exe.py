"""Builds the classroom app: dist/SkyTrAIner/SkyTrAIner.exe, plus a zip for teachers.

Double-click BUILD_EXE.bat (it runs this). Steps:
  1. installs what the app and PyInstaller need into .venv
  2. puts the MediaPipe hand detector (the app learns from its hand keypoints) in the assets
  3. packs everything with PyInstaller (one folder, no Python needed on the school laptop)
  4. starts the packed exe in self-test mode and checks it finds the hand detector
  5. zips the folder: release/SkyTrAIner_Windows.zip
The image model (MobileNetV2) is no longer in the app: since version 0.3 the app
learns from hand keypoints. It is only used in evaluation/ for the comparison.
Everything is logged to reports/build_log.txt.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "tello_gesture" / "assets"
REPORTS = ROOT / "reports"
LOG = REPORTS / "build_log.txt"
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task")


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def run(cmd, **kw):
    say(">", " ".join(map(str, cmd)))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       encoding="utf-8", errors="replace", **kw)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(p.stdout + "\n")
    say("\n".join(p.stdout.strip().splitlines()[-8:]))
    return p.returncode


def step_install():
    say("\n[1/5] Installing PySide6, MediaPipe and PyInstaller")
    return run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                "-e", str(ROOT) + "[app]", "pyinstaller"]) == 0


def step_hand():
    say("\n[2/5] Hand detector (MediaPipe)")
    dst = ASSETS / "hand_landmarker.task"
    if dst.exists() and dst.stat().st_size > 1_000_000:
        say("already there", dst)
        return True
    cache = Path.home() / ".cache" / "tello_gesture" / "hand_landmarker.task"
    if cache.exists():
        shutil.copy2(cache, dst)
        say("copied from", cache)
        return True
    try:
        urllib.request.urlretrieve(HAND_URL, dst)
        say("downloaded", dst.stat().st_size, "bytes")
        return True
    except Exception as e:
        say("download failed:", e)
        return False


def step_pack():
    say("\n[3/5] Packing with PyInstaller (a few minutes)")
    sep = ";" if sys.platform == "win32" else ":"
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
           "--name", "SkyTrAIner",
           "--distpath", str(ROOT / "dist"), "--workpath", str(ROOT / "build"),
           "--specpath", str(ROOT / "build"),
           "--add-data", f"{ASSETS / 'hand_landmarker.task'}{sep}tello_gesture/assets",
           "--collect-all", "mediapipe",
           # T.S: torch and onnxruntime are only for the evaluation, keep them out
           "--exclude-module", "torch", "--exclude-module", "torchvision",
           "--exclude-module", "onnxruntime",
           "--exclude-module", "pandas", "--exclude-module", "pytest",
           str(ROOT / "packaging" / "app_entry.py")]
    return run(cmd, cwd=ROOT) == 0


def step_selftest():
    say("\n[4/5] Self-test of the packed exe")
    exe = ROOT / "dist" / "SkyTrAIner" / "SkyTrAIner.exe"
    out = REPORTS / "selftest.json"
    out.unlink(missing_ok=True)
    try:
        subprocess.run([str(exe), "--selftest", str(out)], timeout=180)
    except Exception as e:
        say("could not start the exe:", e)
        return False
    if not out.exists():
        say("the exe did not write a self-test result")
        return False
    res = json.loads(out.read_text())
    say(json.dumps(res, indent=1))
    return not any(str(v).startswith("ERROR") for v in res.values())


def step_zip():
    say("\n[5/5] Making the zip for teachers")
    rel = ROOT / "release"
    rel.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "packaging" / "TEACHERS.txt", ROOT / "dist" / "SkyTrAIner" / "TEACHERS.txt")
    z = shutil.make_archive(str(rel / "SkyTrAIner_Windows"), "zip", ROOT / "dist")
    say("saved", z, f"{Path(z).stat().st_size / 1e6:.0f} MB")
    return True


def main():
    REPORTS.mkdir(exist_ok=True)
    say("\n==== build", time.strftime("%Y-%m-%d %H:%M:%S"), "====")
    result = {}
    for name, fn in [("install", step_install), ("hand", step_hand),
                     ("pack", step_pack), ("selftest", step_selftest), ("zip", step_zip)]:
        try:
            ok = fn()
        except Exception as e:
            say("ERROR", repr(e))
            ok = False
        result[name] = ok
        if not ok:
            break   # stop at the first failure: without the hand detector the app cannot learn
    (REPORTS / "build_result.json").write_text(json.dumps(result, indent=1))
    say("\nRESULT", json.dumps(result))
    say("ALL GOOD" if all(result.get(k) for k in ("install", "hand", "pack", "selftest", "zip"))
        else "SOMETHING FAILED, see reports/build_log.txt")


if __name__ == "__main__":
    main()
