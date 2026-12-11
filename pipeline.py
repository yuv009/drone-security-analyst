"""One call = one run, saved in its own run folder. Final flow:
  1. YOLO26n-VisDrone + BoT-SORT (640 / conf 0.25 / no tiles) on the whole video
     -> picks the moments worth a VLM call + gives each frame its detector context
  2. VLM describes those frames (with the detector context in the frame label)
  3. Triggers / alerts: VLM risk + tracker rules verified by the VLM -> alerts.json
filter="interval" skips the tracker and uses the old fixed-interval + near-duplicate sampling.
Every run (app or CLI, success or crash) is recorded by explog: events.jsonl + a row in
output/experiments.jsonl."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from describe import describe_keyframes, get_provider
from explog import RunLogger, append_experiment, summarize
from extract import extract_at_times, extract_keyframes
from alerts import build_alerts
from tracking import TrackParams, run_tracking, vlm_selection, yolo_context


def _video_meta(video) -> dict:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    m = {"video_duration_s": round(n / fps, 2), "video_fps": round(fps, 2),
         "video_res": f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"}
    cap.release()
    return m


def run_pipeline(video, run_dir, provider="mock", fps=1.0, threshold=0.5,
                 concurrency=3, limit=0, on_extracted=None, on_result=None,
                 batch_size=1, notes: str = "", source: str = "cli",
                 filter: str = "tracker", triggers=("new_person", "loitering", "crowd"),
                 heartbeat_s: float = 30.0, track_params: TrackParams | None = None,
                 on_tracked=None, on_track_progress=None, on_alerts=None, mission: str = "") -> list[dict]:
    run_dir = Path(run_dir)
    import describe
    describe.MISSION = mission
    log = RunLogger(run_dir, str(video))
    prov = None
    params = {"video": str(video), "provider": provider, "model": None,
              "interval_s": round(1 / fps, 2), "fps": fps, "dedup_threshold": threshold,
              "batch_size": batch_size, "concurrency": concurrency, "limit": limit,
              "notes": notes, "source": source, "filter": filter, "mission": mission[:300]}
    if filter == "tracker":
        tp = track_params or TrackParams()
        params.update({"dedup_threshold": None, "triggers": list(triggers), "heartbeat_s": heartbeat_s,
                       "track_model": tp.model, "track_imgsz": tp.imgsz, "track_conf": tp.conf,
                       "track_tiles": tp.tiles})
    timings, results, status, error, res = {}, [], "ok", None, None
    try:
        prov = get_provider(provider)
        params["model"] = getattr(prov, "model", provider)
        vm = _video_meta(video)
        log.event("start", **params, **vm)

        t0 = time.time()
        if filter == "tracker":
            # stage 1: object tracker decides WHICH moments are worth a VLM call
            res = run_tracking(video, tp, on_progress=on_track_progress)
            sel = vlm_selection(res, tuple(triggers), vlm_interval_s=1 / fps, pad_s=1.0,
                                heartbeat_s=heartbeat_s)
            timings["track_s"] = round(time.time() - t0, 2)
            (run_dir).mkdir(parents=True, exist_ok=True)
            (run_dir / "tracking.json").write_text(json.dumps(
                {k: res[k] for k in ("params", "size", "tracks", "events", "stats")} | {"selection": sel},
                indent=1))
            log.event("tracked", seconds=timings["track_s"], **{f"trk_{k}": v for k, v in res["stats"].items()
                      if k in ("tracks", "person_tracks", "vehicle_tracks", "events", "ms_per_frame")},
                      **{f"sel_{k}": v for k, v in sel["stats"].items()})
            if on_tracked:
                on_tracked(res, sel)
            kf_objs = extract_at_times(video, run_dir / "frames", sel["selected"])
            reason = {round(x["t"] * vm["video_fps"]): x["reason"] for x in sel["selected"]}
            kfs = [asdict(k) | {"reason": reason.get(k.source_index, "trigger"),
                                "yolo": yolo_context(res, k.timestamp_s),
                                "dets": min(res["frames"], key=lambda f: abs(f["t"] - k.timestamp_s))["dets"]
                                        if res["frames"] else []} for k in kf_objs]
            (run_dir / "frames" / "keyframes.json").write_text(json.dumps(kfs, indent=2))
            sampled = sel["stats"]["baseline_frames"]
        else:
            kfs = [asdict(k) for k in extract_keyframes(video, run_dir / "frames",
                                                         sample_fps=fps, change_threshold=threshold)]
            sampled = int(vm["video_duration_s"] * fps)
        total_kept = len(kfs)
        if limit:
            kfs = kfs[:limit]
        timings["extract_s"] = round(time.time() - t0 - timings.get("track_s", 0), 2)
        log.event("extracted", kept=total_kept, to_describe=len(kfs),
                  sampled=sampled, seconds=timings["extract_s"], **vm)
        if on_extracted:
            on_extracted(total_kept, len(kfs))

        t1 = time.time()
        results = asyncio.run(describe_keyframes(
            kfs, prov, concurrency, run_dir / "descriptions.jsonl", on_result=on_result,
            batch_size=batch_size, on_event=log))
        timings["describe_s"] = round(time.time() - t1, 2)
        timings["total_s"] = round(time.time() - t0, 2)
        if results and all(r["error"] for r in results):
            status, error = "all_failed", results[0]["error"]

        # stage 3: triggers / alerts, decided after the VLM has looked
        al = build_alerts(results, res["events"] if res else [])
        (run_dir / "alerts.json").write_text(json.dumps(al, indent=1))
        log.event("alerts", **al["stats"])
        for a in al["alerts"]:
            log.event("alert", t_s=a["t"], alert_kind=a["kind"], severity=a["severity"], status=a["status"],
                      detail=a["detail"][:160])
        if on_alerts:
            on_alerts(al)
        return results
    except Exception as e:
        status, error = "crashed", f"{type(e).__name__}: {e}"
        raise
    finally:                                                # always recorded, even on crash
        row = summarize(run_dir, params, results, log.events, timings, status, error)
        row["log_file"] = str(log.log_file)
        log.event("end", status=status, error=error)
        log.write_summary(row)
        log.close()
        (run_dir / "meta.json").write_text(json.dumps(row, indent=2))
        append_experiment(row)
