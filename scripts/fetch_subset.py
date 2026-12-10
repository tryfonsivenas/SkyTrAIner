"""Download only the HaGRID images we need, without the 119 GB archive.

The 512 px HaGRID archive is one big zip on a server that supports HTTP range
requests. We read its table of contents once and then fetch just the images
listed in data/manifest.json (about 62,000 images, roughly 5-8 GB).

Safe to stop and run again: images already on disk are skipped.
Progress goes to the window and to reports/fetch_log.txt.
"""

import io
import json
import os
import struct
import sys
import threading
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/hagridv2_512.zip"
OUT = ROOT / "data" / "hagrid512"
TOC = ROOT / "data" / "hagrid512_toc.json"
LOG = open(ROOT / "reports" / "fetch_log.txt", "a", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()


def get_range(start, end, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise RuntimeError(f"server answered {r.status}, not 206 (no range support?)")
                return r.read()
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


class HttpFile(io.RawIOBase):
    """Seekable read-only view of the remote zip, for zipfile to read the TOC."""

    def __init__(self):
        req = urllib.request.Request(URL, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        data = get_range(self.pos, min(self.size, self.pos + n) - 1)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def load_toc():
    if TOC.exists():
        return json.loads(TOC.read_text())
    say("Reading the table of contents of the archive (one time, about 100-150 MB)...")
    t0 = time.time()
    f = HttpFile()
    say(f"  archive size {f.size / 1e9:.1f} GB")
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
    toc = {}
    for zi in z.infolist():
        if not zi.filename.lower().endswith((".jpg", ".jpeg")):
            continue
        p = Path(zi.filename)
        toc[f"{p.parent.name}/{p.stem}"] = [zi.header_offset, zi.compress_size, zi.compress_type,
                                            len(zi.filename.encode("utf-8"))]
    TOC.write_text(json.dumps(toc))
    say(f"  {len(toc):,} images listed in {time.time() - t0:.0f} s")
    return toc


def fetch_one(key, entry, dest):
    off, csize, ctype, nlen = entry
    head = get_range(off, off + 29)
    sig, _, _, _, _, _, _, _, _, n, m = struct.unpack("<IHHHHHIIIHH", head)
    if sig != 0x04034B50:
        raise RuntimeError(f"bad local header for {key}")
    start = off + 30 + n + m
    data = get_range(start, start + csize - 1)
    if ctype == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif ctype != zipfile.ZIP_STORED:
        raise RuntimeError(f"unsupported compression {ctype} for {key}")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return len(data)


def main():
    man = json.loads((ROOT / "evaluation" / "hagrid_manifest.json").read_text())
    toc = load_toc()
    todo, missing = [], []
    for im in man["images"]:
        key = f"{im['gesture']}/{im['id']}"
        dest = OUT / im["gesture"] / f"{im['id']}.jpg"
        if dest.exists():
            continue
        if key not in toc:
            missing.append(key)
            continue
        todo.append((key, toc[key], dest))
    if missing:
        say(f"WARNING: {len(missing)} images of the manifest are not in the archive, e.g. {missing[:3]}")
    say(f"{len(man['images']) - len(todo) - len(missing):,} already on disk, {len(todo):,} to download")
    for g in man["gestures"]:
        (OUT / g).mkdir(parents=True, exist_ok=True)

    t0, done, nbytes, errors = time.time(), 0, 0, 0
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = {ex.submit(fetch_one, *t): t[0] for t in todo}
        for fu in as_completed(futs):
            try:
                b = fu.result()
                with lock:
                    done += 1; nbytes += b
            except Exception as e:
                errors += 1
                LOG.write(f"error {futs[fu]}: {e!r}\n")
            if (done + errors) % 500 == 0 or done + errors == len(todo):
                el = time.time() - t0
                rate = done / el if el else 0
                left = (len(todo) - done - errors) / rate / 60 if rate else 0
                say(f"  {done:,}/{len(todo):,} images, {nbytes / 1e9:.2f} GB, "
                    f"{errors} errors, about {left:.0f} min left")
    say(f"Finished: {done:,} downloaded, {errors} errors. Run again to retry the errors.")
    (ROOT / "reports" / "fetch_done.json").write_text(json.dumps(
        {"downloaded": done, "errors": errors, "missing": len(missing), "time": time.strftime("%Y-%m-%d %H:%M:%S")}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        say(traceback.format_exc())
        sys.exit(1)
