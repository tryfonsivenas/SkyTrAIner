"""Results of lab sessions (real camera, virtual or real Tello).

    python evaluation/analyze_lab.py path/to/flight_*.csv [more logs...]

A lab session is started from the teacher settings in the app. The log has,
for every frame, the phase of the script and the movement that was asked for.
For every 'show' prompt we take the first command the app sent:
right movement, wrong movement, or none, and the time from the start of the
prompt to that command. During 'relaxed' and 'away' no command was asked for,
so every command there is an unwanted command; we report them per minute.
With the real drone we also report how many commands the drone confirmed and
the time from sending to confirmation.
"""

from __future__ import annotations

import csv
import statistics as st
import sys
from collections import defaultdict


def segments(rows):
    """Contiguous runs of frames with the same (phase, expected)."""
    segs, cur = [], None
    for r in rows:
        if not r.get("frame") or not r.get("lab_phase"):
            continue
        key = (r["lab_phase"], r["expected"])
        t = float(r["time"])
        if cur and cur["key"] == key and t - cur["t1"] < 1.0:
            cur["t1"] = t
        else:
            cur = {"key": key, "t0": t, "t1": t}
            segs.append(cur)
    return segs


def analyse(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    segs = segments(rows)
    cmds = [r for r in rows if r.get("command") and r.get("safety") in ("ok", "sent", "failed")
            and r.get("label") not in ("key", "takeoff", "land")]
    # one row per command attempt: 'sent' for the real drone, 'ok' for the virtual one
    attempts = [r for r in cmds if r["safety"] == "sent" or (r["safety"] == "ok" and r.get("drone") != "real")]
    res = defaultdict(list)
    for s in segs:
        phase, exp = s["key"]
        inside = [r for r in attempts if s["t0"] <= float(r["sent_time"] or r["time"]) <= s["t1"] + 0.07]
        if phase == "show":
            if not inside:
                res["show"].append(("missed", None, exp))
            else:
                f = inside[0]
                lat = float(f["sent_time"] or f["time"]) - s["t0"]
                res["show"].append(("correct" if f["label"] == exp else "wrong", lat, exp))
            res["extra_in_show"].append(max(0, len(inside) - 1))
        elif phase in ("relaxed", "away"):
            res[phase + "_time"].append(s["t1"] - s["t0"])
            res[phase + "_cmds"].append(len(inside))
        elif phase == "get_ready":
            res["ready_cmds"].append(len(inside))
    confirmed = [r for r in cmds if r["safety"] == "ok" and r.get("drone") == "real"]
    failed = [r for r in cmds if r["safety"] == "failed"]
    conf_lat = [float(r["done_time"]) - float(r["sent_time"]) for r in confirmed if r["done_time"] and r["sent_time"]]
    return res, len(confirmed), len(failed), conf_lat


def main(paths):
    for p in paths:
        res, n_ok, n_fail, conf_lat = analyse(p)
        show = res["show"]
        n = len(show)
        print(f"\n{p}")
        if not n:
            print("  no lab session in this log"); continue
        c = sum(1 for o, _, _ in show if o == "correct"); w = sum(1 for o, _, _ in show if o == "wrong")
        lat = [l for o, l, _ in show if o == "correct"]
        print(f"  prompts: {n}  right command {c} ({c/n:.0%})  wrong {w} ({w/n:.0%})  none {n-c-w} ({(n-c-w)/n:.0%})")
        if lat:
            print(f"  time to the right command: median {st.median(lat):.2f} s, range {min(lat):.2f} to {max(lat):.2f} s")
        per_move = defaultdict(lambda: [0, 0])
        for o, _, e in show:
            per_move[e][0] += o == "correct"; per_move[e][1] += 1
        print("  per movement: " + ", ".join(f"{m} {a}/{b}" for m, (a, b) in sorted(per_move.items())))
        for ph in ("relaxed", "away"):
            t = sum(res[ph + "_time"]) / 60; k = sum(res[ph + "_cmds"])
            if t:
                print(f"  unwanted commands while '{ph}': {k} in {t:.1f} min ({k/t:.2f} per minute)")
        print(f"  extra commands while a movement was held: {sum(res['extra_in_show'])} (cooldown 1 s, so up to 3 are expected in 4 s)")
        print(f"  commands during 'get ready' transitions: {sum(res['ready_cmds'])}")
        b = res["blocked_by_safety"]
        if b:
            from collections import Counter
            print(f"  commands refused by the safety envelope: {len(b)} " + str(dict(Counter(r['safety'] for r in b))))
        if n_ok or n_fail:
            print(f"  real drone: {n_ok} confirmed, {n_fail} failed"
                  + (f", sent to confirmed median {st.median(conf_lat):.2f} s" if conf_lat else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
