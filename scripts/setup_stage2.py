"""Second half of the Windows setup: libraries, tests, GPU check, HaGRID annotations.

Run by setup_windows.bat inside the virtual environment. Safe to run again:
finished steps are skipped. Everything is logged to reports/.
"""

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DATA = ROOT / "data"
REPORTS.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
LOG = open(REPORTS / "setup_log.txt", "a", encoding="utf-8")

ANNOTATIONS_URL = ("https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/"
                   "hagrid_v2/annotations_with_landmarks/annotations.zip")


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def run(cmd, **kw):
    say(">", " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       encoding="utf-8", errors="replace", **kw)
    tail = "\n".join(p.stdout.strip().splitlines()[-25:])
    say(tail)
    return p.returncode, p.stdout


def pip(*args):
    return run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *args])


def pc_report():
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version,
            "platform": platform.platform(), "cpu_count": os.cpu_count()}
    drives = {}
    for letter in "CDEFGH":
        try:
            u = shutil.disk_usage(f"{letter}:\\")
            drives[letter] = {"free_gb": round(u.free / 1e9, 1), "total_gb": round(u.total / 1e9, 1)}
        except OSError:
            pass
    info["drives"] = drives
    try:
        import ctypes

        class MEM(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("total", "avail", "a", "b", "c", "d", "e")]
        m = MEM(); m.dwLength = ctypes.sizeof(MEM)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        info["ram_gb"] = round(m.total / 1e9, 1)
    except Exception as e:
        info["ram_gb"] = f"unknown ({e})"
    code, out = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                     "--format=csv,noheader"])
    info["gpu"] = out.strip() if code == 0 else "nvidia-smi failed"
    return info


def main():
    say("\n==== setup", time.strftime("%Y-%m-%d %H:%M:%S"), "====")
    report = pc_report()

    say("\n[1/5] Installing the SkyTrAIner library and its dependencies")
    code, _ = pip("-e", str(ROOT) + "[dev]")
    report["install_library"] = code == 0

    say("\n[2/5] Running the tests (no drone or camera needed)")
    code, out = run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT)
    report["tests"] = out.strip().splitlines()[-1] if out.strip() else "no output"

    say("\n[3/5] Installing PyTorch with CUDA (for the evaluation only, about 2.5 GB)")
    code, _ = pip("torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu124")
    code, out = run([sys.executable, "-c",
                     "import torch;print(torch.__version__, torch.cuda.is_available(),"
                     " torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"])
    report["torch"] = out.strip().splitlines()[-1] if out.strip() else "failed"

    say("\n[4/5] Downloading the HaGRID annotations (no images yet)")
    zpath = DATA / "annotations.zip"
    adir = DATA / "hagrid_annotations"
    try:
        if not adir.exists():
            if not zpath.exists():
                t0 = time.time()

                def hook(blocks, bs, total):
                    if blocks % 2000 == 0:
                        done = blocks * bs / 1e6
                        print(f"\r  {done:,.0f} MB of {total / 1e6:,.0f} MB", end="", flush=True)
                urllib.request.urlretrieve(ANNOTATIONS_URL, zpath.with_suffix(".part"), hook)
                zpath.with_suffix(".part").rename(zpath)
                say(f"\n  downloaded {zpath.stat().st_size / 1e6:,.0f} MB in {time.time() - t0:,.0f} s")
            with zipfile.ZipFile(zpath) as z:
                z.extractall(adir)
        report["annotations"] = "ok"
    except Exception as e:
        say("  download failed:", repr(e))
        report["annotations"] = f"failed: {e!r}"

    say("\n[5/5] Counting images per person and per gesture in the annotations")
    if report["annotations"] == "ok":
        code, out = run([sys.executable, str(ROOT / "scripts" / "hagrid_stats.py"),
                         str(adir), str(REPORTS / "hagrid_stats.json")])
        report["hagrid_stats"] = code == 0

    (REPORTS / "pc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    say("\nSaved reports/pc_report.json")
    say(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        say(traceback.format_exc())
        raise
