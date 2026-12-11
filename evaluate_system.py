"""Evaluation: does YOLO save money without losing accuracy?

Same labelled clips, three configs:
  A  no_yolo     fixed interval (1 frame / N s) -> VLM -> alerts          (baseline)
  B  yolo_only   YOLO + tracker rules -> alerts, no VLM                    (zero API cost)
  C  yolo_vlm    YOLO picks frames -> VLM -> alerts                        (our pipeline)

Labels: <clip>.events.json next to each clip:
  {"negative": false, "events": [{"start": 3.0, "end": 9.5, "type": "civilian_vehicle", "note": "..."}]}
A labelled event is DETECTED if an alert of severity >= medium overlaps [start - tol, end + tol].
An alert that overlaps no labelled event is a FALSE ALARM.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from alerts import SEV, build_alerts
from missions import MILITARY_BASE
from pipeline import run_pipeline
from ui_utils import LIBRARY

EVAL_DIR = Path("output/eval")
CONFIGS = {"A_no_yolo": "A · No YOLO (every N s → VLM)", "B_yolo_only": "B · YOLO rules only (no VLM)",
           "C_yolo_vlm": "C · YOLO → VLM (ours)"}
EVENT_TYPES = ["civilian_vehicle", "civilian_person", "suspicious_activity", "crowd", "other"]


def labels_path(clip) -> Path:
    return Path(clip).with_suffix(".events.json")


def labelled_clips() -> list[Path]:
    return sorted(p.with_name(p.name.replace(".events.json", ".mp4")) for p in LIBRARY.rglob("*.events.json")
                  if p.with_name(p.name.replace(".events.json", ".mp4")).exists())


def score(alerts, events, tol=2.0, min_sev="medium"):
    trig = [a for a in alerts if SEV.index(a["severity"]) >= SEV.index(min_sev)]
    hit = lambda a, e: a["t"] <= e["end"] + tol and a.get("last_t", a["t"]) >= e["start"] - tol
    detected, ttd = 0, []
    for e in events:
        hs = [a for a in trig if hit(a, e)]
        if hs:
            detected += 1
            ttd.append(max(0.0, min(a["t"] for a in hs) - e["start"]))
    false = [a for a in trig if not any(hit(a, e) for e in events)]
    return {"events": len(events), "detected": detected, "alerts": len(trig), "false_alarms": len(false),
            "ttd": ttd}


def run_eval(clips, provider="gemini", interval_s=2.0, batch=5, mission=MILITARY_BASE,
             triggers=("new_person", "loitering", "crowd", "civilian_vehicle"), on_progress=None) -> Path:
    out = EVAL_DIR / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, clip in enumerate(clips):
        lab = json.loads(labels_path(clip).read_text())
        name = Path(clip).stem
        if on_progress:
            on_progress(i / len(clips), f"{name}: A (no YOLO)")
        da = out / name / "A_no_yolo"
        t0 = time.time()
        run_pipeline(clip, da, provider, 1 / interval_s, 0.0, 2, 0, batch_size=batch, source="eval",
                     filter="interval", mission=mission, notes=f"eval A {out.name}")
        wall_a = time.time() - t0
        if on_progress:
            on_progress((i + .5) / len(clips), f"{name}: C (YOLO → VLM)")
        dc = out / name / "C_yolo_vlm"
        t0 = time.time()
        run_pipeline(clip, dc, provider, 1 / interval_s, 0.0, 2, 0, batch_size=batch, source="eval",
                     filter="tracker", triggers=triggers, heartbeat_s=30.0, mission=mission,
                     notes=f"eval C {out.name}")
        wall_c = time.time() - t0
        ma, mc = (json.loads((d / "meta.json").read_text()) for d in (da, dc))
        trk = json.loads((dc / "tracking.json").read_text())
        dur = trk["stats"]["duration_s"]
        b_alerts = build_alerts([], trk["events"])["alerts"]         # B = C's tracker, no VLM
        per = {
            "A_no_yolo": (json.loads((da / "alerts.json").read_text())["alerts"], ma, wall_a),
            "B_yolo_only": (b_alerts, {"frames_sent": 0, "api_requests": 0, "tokens_in": 0, "tokens_out": 0},
                            mc.get("track_s", 0)),
            "C_yolo_vlm": (json.loads((dc / "alerts.json").read_text())["alerts"], mc, wall_c),
        }
        for cfg, (al, m, wall) in per.items():
            s = score(al, lab["events"])
            rows.append({"clip": name, "negative": lab.get("negative", False), "duration_s": dur, "config": cfg,
                         **{k: v for k, v in s.items() if k != "ttd"},
                         "ttd_mean_s": round(sum(s["ttd"]) / len(s["ttd"]), 2) if s["ttd"] else None,
                         "frames_sent": m.get("frames_sent", 0), "api_requests": m.get("api_requests", 0),
                         "tokens_in": m.get("tokens_in", 0) or 0, "tokens_out": m.get("tokens_out", 0) or 0,
                         "processing_s": round(wall, 1), "run_dir": str(dc if cfg != "A_no_yolo" else da),
                         "alert_list": [{k: a[k] for k in ("t", "severity", "kind", "status")} for a in al]})
    (out / "results.json").write_text(json.dumps({"provider": provider, "interval_s": interval_s,
                                                  "triggers": list(triggers), "mission": mission,
                                                  "clips": [str(c) for c in clips], "rows": rows}, indent=1))
    if on_progress:
        on_progress(1.0, "done")
    return out


def summarize(rows, price_in=0.10, price_out=0.40):
    """price_* = USD per 1M tokens (edit to the model's current price)."""
    out = []
    for cfg, label in CONFIGS.items():
        r = [x for x in rows if x["config"] == cfg]
        if not r:
            continue
        ev, det = sum(x["events"] for x in r), sum(x["detected"] for x in r)
        al, fa = sum(x["alerts"] for x in r), sum(x["false_alarms"] for x in r)
        mins = sum(x["duration_s"] for x in r) / 60
        neg = [x for x in r if x["negative"]]
        ttd = [x["ttd_mean_s"] for x in r if x["ttd_mean_s"] is not None]
        tin, tout = sum(x["tokens_in"] for x in r), sum(x["tokens_out"] for x in r)
        out.append({"config": label,
                    "recall": round(det / ev, 2) if ev else None,
                    "precision": round((al - fa) / al, 2) if al else None,
                    "false_alarms_per_min": round(fa / mins, 2) if mins else None,
                    "negative_clips_clean": f"{sum(x['alerts'] == 0 for x in neg)}/{len(neg)}" if neg else "—",
                    "time_to_detect_s": round(sum(ttd) / len(ttd), 1) if ttd else None,
                    "frames_to_vlm": sum(x["frames_sent"] for x in r),
                    "api_requests": sum(x["api_requests"] for x in r),
                    "tokens": tin + tout,
                    "cost_usd": round((tin * price_in + tout * price_out) / 1e6, 5),
                    "processing_s": round(sum(x["processing_s"] for x in r), 1)})
    return out
