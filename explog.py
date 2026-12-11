"""Experiment logging: every pipeline run is recorded automatically.

  process logs/<YYYY-MM-DD_HH-MM-SS>__<video>.log   human-readable log of one run, written live
  process logs/experiments.jsonl                    master log, one row per run, append-only
  output/runs/<run_id>/events.jsonl                 machine-readable timeline (used by the app)
  output/runs/<run_id>/meta.json                    full summary of the run (= master-log row)

If the video has a `<name>.labels.json` next to it (DCSASS merged), the run is also scored
against ground truth: a frame counts as "flagged" when the model's risk_hint is medium/high.
"""
from __future__ import annotations

import json
import statistics
import threading
import time
from collections import Counter
from pathlib import Path

LOG_DIR = Path("process logs")
EXPERIMENTS = LOG_DIR / "experiments.jsonl"
_lock = threading.Lock()


class RunLogger:
    """Event log for one run: JSON lines for the app + a timestamped readable .log file in
    `process logs/`. Thread-safe; flushes every line, so a crash still leaves a full log."""

    def __init__(self, run_dir: Path, video: str = ""):
        run_dir.mkdir(parents=True, exist_ok=True)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "events.jsonl"
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.log_file = LOG_DIR / f"{stamp}__{Path(video).stem or run_dir.name}.log"
        self.t0 = time.perf_counter()
        self.events: list[dict] = []
        self._f = open(self.path, "a", encoding="utf-8")
        self._txt = open(self.log_file, "a", encoding="utf-8")
        self._txt.write(f"PROCESS LOG  {stamp}\nrun folder:  {run_dir}\n{'=' * 72}\n")

    def __call__(self, event: dict):
        self.event(**event)

    def event(self, kind: str, **data):
        e = {"t": round(time.perf_counter() - self.t0, 3), "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
             "kind": kind, **data}
        with _lock:
            self.events.append(e)
            self._f.write(json.dumps(e) + "\n")
            self._f.flush()
            self._txt.write(self._fmt(e) + "\n")
            self._txt.flush()

    @staticmethod
    def _fmt(e: dict) -> str:
        t = f"[{e['ts']} +{e['t']:7.2f}s]"
        k = e["kind"]
        if k == "start":
            keys = ["video", "filter", "provider", "model", "interval_s", "dedup_threshold", "batch_size",
                    "concurrency", "limit", "video_duration_s", "video_fps", "video_res", "source", "notes"]
            return f"{t} START\n" + "\n".join(f"    {x:17}: {e.get(x)}" for x in keys)
        if k == "tracked":
            return (f"{t} TRACKED    {e.get('trk_tracks')} tracks ({e.get('trk_person_tracks')} people, "
                    f"{e.get('trk_vehicle_tracks')} vehicles), {e.get('trk_events')} rule events, "
                    f"{e.get('sel_triggers')} triggers -> {e.get('sel_vlm_frames')} frames for the VLM "
                    f"(vs {e.get('sel_baseline_frames')} fixed-interval, saving {e.get('sel_saving_pct')}%) "
                    f"in {e['seconds']}s")
        if k == "alerts":
            return (f"{t} ALERTS     {e['alerts']} alerts (high {e['alerts_high']}, medium {e['alerts_medium']}, "
                    f"low {e['alerts_low']}); tracker rules confirmed by VLM {e['rule_events_confirmed_by_vlm']}, "
                    f"dismissed by VLM {e['rule_events_dismissed_by_vlm']}")
        if k == "alert":
            return f"{t} ALERT      [{e['severity'].upper():6}] t={e['t_s']:.1f}s {e['alert_kind']} ({e['status']}): {e['detail']}"
        if k == "extracted":
            return (f"{t} EXTRACTED  kept {e['kept']} keyframes of ~{e['sampled']} sampled "
                    f"in {e['seconds']}s -> describing {e['to_describe']}")
        if k == "request":
            ids = e["frame_ids"]
            span = f"{ids[0]}-{ids[-1]}" if len(ids) > 1 else str(ids[0])
            line = (f"{t} REQUEST    frames {span:>9} ({len(ids)}) attempt {e['attempt']}  "
                    f"{e['status']:>14}  {e['latency_s']:6.2f}s  {e['image_kb']}KB")
            if e["status"] == "ok":
                line += f"  tokens {e.get('tokens_in', 0)}/{e.get('tokens_out', 0)}"
                if e.get("missing"):
                    line += f"  MISSING {e['missing']}"
            else:
                line += f"\n    detail: {e.get('detail', '')}"
            return line
        if k == "end":
            return f"{t} END        status={e['status']}" + (f"  error={e['error']}" if e.get("error") else "")
        return f"{t} {k.upper()} {json.dumps({x: v for x, v in e.items() if x not in ('t', 'ts', 'kind')})}"

    def write_summary(self, row: dict):
        with _lock:
            self._txt.write(f"{'=' * 72}\nSUMMARY\n")
            for k, v in row.items():
                if v not in (None, "", {}):
                    self._txt.write(f"    {k:20}: {v}\n")
            self._txt.flush()

    def close(self):
        self._f.close()
        self._txt.close()


# ---------------------------------------------------------------- ground truth
def load_labels(video) -> dict | None:
    p = Path(video).with_suffix(".labels.json")
    return json.loads(p.read_text()) if p.exists() else None


def evaluate(results: list[dict], labels: dict) -> dict:
    """Frame-level detection quality vs per-segment ground truth."""
    segs = labels["segments"]

    def truth(t):
        for s in segs:
            if s["t0"] <= t < s["t1"]:
                return s["label"]
        return None

    tp = fp = fn = tn = 0
    for r in results:
        y = truth(r["timestamp_s"])
        if y is None or not r["description"]:
            continue
        pred = r["description"].get("risk_hint") in ("medium", "high")
        tp += pred and y == 1
        fp += pred and y == 0
        fn += (not pred) and y == 1
        tn += (not pred) and y == 0
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    r3 = lambda x: round(x, 3) if x is not None else None
    return {"gt_category": labels.get("category"), "gt_frames": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": r3(prec), "recall": r3(rec), "f1": r3(f1),
            "accuracy": r3((tp + tn) / n) if n else None,
            "false_alarm_rate": r3(fp / (fp + tn)) if fp + tn else None}


# ---------------------------------------------------------------- summary row
def summarize(run_dir: Path, params: dict, results: list[dict], events: list[dict],
              timings: dict, status: str = "ok", error: str | None = None) -> dict:
    reqs = [e for e in events if e["kind"] == "request"]
    ok_reqs = [e for e in reqs if e["status"] == "ok"]
    lat = [e["latency_s"] for e in ok_reqs]
    ok = [r for r in results if r.get("description")]
    risks = Counter(r["description"].get("risk_hint", "none") for r in ok)
    objs = Counter(o.get("type", "other") for r in ok for o in r["description"].get("objects", []))
    extracted = next((e for e in events if e["kind"] == "extracted"), {})

    row = {
        "run_id": run_dir.name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "status": status,
        **params,
        "video_duration_s": extracted.get("video_duration_s"),
        "sampled_frames": extracted.get("sampled"), "keyframes_kept": extracted.get("kept"),
        "frames_sent": len(results), "described": len(ok), "frame_errors": len(results) - len(ok),
        "api_requests": len({tuple(e["frame_ids"]) for e in reqs}),
        "api_attempts": len(reqs), "retries": len(reqs) - len({tuple(e["frame_ids"]) for e in reqs}),
        "http_429": sum(e["status"] == "http_429" for e in reqs),
        "parse_errors": sum(e["status"] not in ("ok",) and not e["status"].startswith("http") for e in reqs),
        "latency_mean_s": round(statistics.mean(lat), 2) if lat else None,
        "latency_max_s": max(lat) if lat else None,
        "tokens_in": sum(e.get("tokens_in", 0) for e in ok_reqs),
        "tokens_out": sum(e.get("tokens_out", 0) for e in ok_reqs),
        **timings,
        "risk_none": risks["none"], "risk_low": risks["low"],
        "risk_medium": risks["medium"], "risk_high": risks["high"],
        "objects_total": sum(objs.values()), "object_types": dict(objs),
        "error": error,
    }
    al = next((e for e in events if e["kind"] == "alerts"), None)
    if al:
        row.update({k: v for k, v in al.items() if k not in ("t", "ts", "kind")})
    tracked = next((e for e in events if e["kind"] == "tracked"), None)
    if tracked:
        row.update({k: v for k, v in tracked.items() if k.startswith(("trk_", "sel_"))})
    labels = load_labels(params["video"])
    if labels and results:
        row.update(evaluate(results, labels))
    return row


def append_experiment(row: dict):
    EXPERIMENTS.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(EXPERIMENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def load_experiments() -> list[dict]:
    if not EXPERIMENTS.exists():
        return []
    return [json.loads(l) for l in EXPERIMENTS.read_text(encoding="utf-8").splitlines() if l.strip()]
