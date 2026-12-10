"""'Why did the drone do that?' A one-page report of a session, built from
the CSV log and the saved camera frames."""

from __future__ import annotations

import base64
import csv
import html
from collections import Counter
from pathlib import Path

# T.S: Greek version of these sentences for the kids? Later, after the paper.
EXPLAIN = {
    "ok": "Executed (confirmed by the drone, or done by the virtual drone).",
    "sent": "Sent to the drone, waiting for its answer.",
    "failed": "Sent, but the drone reported an error. Not executed.",
    "outside_horizontal_box": "Blocked: the move would leave the safety box.",
    "above_ceiling": "Blocked: the move would go above the ceiling.",
    "below_floor": "Blocked: the move would go too close to the floor.",
    "not_airborne": "Blocked: the drone was on the ground.",
    "already_airborne": "Blocked: the drone was already flying.",
    "no_hand": "Ignored: the model named this gesture, but no hand was in view.",
    "blocked_class": "Ignored: this gesture did not pass the readiness check.",
    "operator": "Emergency stop by the operator.",
}


def _img(log_path: Path, rel: str) -> str:
    p = log_path.parent / rel
    if not rel or not p.exists():
        return ""
    data = base64.b64encode(p.read_bytes()).decode()
    return f'<img src="data:image/jpeg;base64,{data}" alt="camera frame">'


def build_report(log_path: str | Path, out_path: str | Path | None = None) -> Path:
    log_path = Path(log_path)
    with open(log_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    frames = [r for r in rows if r["frame"] != ""]
    commands = [r for r in rows if r["command"]]
    ignored = [r for r in rows if r["filter_reason"] in ("no_hand", "blocked_class")]
    reasons = Counter(r["filter_reason"] for r in frames)
    executed = [r for r in commands if r["safety"] == "ok"]
    n_exec = len(executed)  # T.S: was going to show this per gesture, not used yet
    blocked = [r for r in commands if r["safety"] not in ("ok", "operator", "sent", "failed")]
    t0 = float(rows[0]["time"]) if rows else 0.0

    def clock(r):
        return f"{float(r['time']) - t0:6.1f} s"

    def event_row(r, what, why):
        conf = f"{float(r['confidence']):.0%}" if r["confidence"] else ""
        delay = ""
        if r.get("onset_time") and r.get("done_time"):
            delay = f"{float(r['done_time']) - float(r['onset_time']):.2f} s"
        return (f"<tr><td>{clock(r)}</td><td>{_img(log_path, r.get('image', ''))}</td>"
                f"<td>{html.escape(r['label'])}</td><td>{conf}</td>"
                f"<td>{html.escape(what)}</td><td>{html.escape(why)}</td><td>{delay}</td></tr>")

    # a real-drone command has a "sent" row and then an "ok" or "failed" row; show only the outcome
    finished = {(r["command"], r["sent_time"]) for r in commands if r["safety"] in ("ok", "failed")}
    shown = [r for r in commands if not (r["safety"] == "sent" and (r["command"], r["sent_time"]) in finished)]
    events = sorted(shown + [r for r in ignored if not r["command"]], key=lambda r: float(r["time"]))
    body = []
    i = 0
    while i < len(events):
        r = events[i]
        if r["command"]:
            why = EXPLAIN.get(r["safety"], r["safety"])
            body.append(event_row(r, r["command"], why))
            i += 1
            continue
        # consecutive ignored frames of the same gesture become one row
        j = i
        while (j + 1 < len(events) and not events[j + 1]["command"]
               and events[j + 1]["label"] == r["label"]
               and events[j + 1]["filter_reason"] == r["filter_reason"]):
            j += 1
        n = j - i + 1
        why = EXPLAIN[r["filter_reason"]] + (f" ({n} frames in a row)" if n > 1 else "")
        body.append(event_row(r, "(nothing)", why))
        i = j + 1

    # confidence trace as an inline SVG
    # (simple line, no axes. T.S: add the threshold line on top, would help the kids)
    pts = ""
    if len(frames) > 1:
        t1 = float(frames[-1]["time"]) - t0 or 1.0
        pts = " ".join(f"{600 * (float(r['time']) - t0) / t1:.1f},{100 - 100 * float(r['confidence']):.1f}"
                       for r in frames)
    svg = (f'<svg viewBox="0 0 600 100" preserveAspectRatio="none" role="img" '
           f'aria-label="Model confidence over time"><polyline fill="none" stroke="currentColor" '
           f'stroke-width="1" points="{pts}"/></svg>') if pts else ""

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Flight report</title><style>
body{{font-family:system-ui,sans-serif;margin:16px;max-width:980px;background:#fff;color:#111}}
@media (prefers-color-scheme:dark){{body{{background:#111;color:#eee}}td,th{{border-color:#444}}}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:6px;text-align:left;vertical-align:top}}
img{{width:120px;height:auto;display:block}}svg{{width:100%;height:100px}}.k{{display:flex;gap:24px;flex-wrap:wrap}}
.k div{{min-width:120px}}.k b{{font-size:1.6em;display:block}}.wrap{{overflow-x:auto}}
</style></head><body>
<h1>Why did the drone do that?</h1>
<p>{html.escape(log_path.name)}</p>
<div class="k"><div><b>{len(frames)}</b>camera frames</div><div><b>{len(executed)}</b>commands executed</div>
<div><b>{len(blocked)}</b>blocked by the safety envelope</div>
<div><b>{reasons.get('no_hand', 0)}</b>frames where the model saw a gesture without a hand</div>
<div><b>{reasons.get('low_confidence', 0)}</b>frames below the confidence needed</div></div>
<h2>Model confidence over time</h2>{svg}
<h2>Events</h2><div class="wrap"><table><tr><th>Time</th><th>Camera</th><th>Model said</th><th>Confidence</th>
<th>Command</th><th>What happened</th><th>Gesture to end of move</th></tr>{''.join(body)}</table></div>
</body></html>"""
    out = Path(out_path) if out_path else log_path.with_suffix(".html")
    out.write_text(page, encoding="utf-8")
    return out
