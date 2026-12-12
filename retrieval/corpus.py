"""Build the retrieval corpus for the labelled eval clips.

Per clip:
  * frame items  - one per second (1 fps grid) + every frame the VLM reviewed (exact frame, with caption)
  * crop items   - up to 3 crops per YOLO track (highest confidence, >= 2 s apart), with context padding
Every item carries YOLO tags (every frame goes through YOLO), real KLV telemetry, and the VLM fields
(vlm_reviewed / selection_reason / vlm_risk / caption, caption_source = vlm | yolo_template).
Metadata is flat (lists of strings, numbers) so it can go to Pinecone unchanged.

    python -m retrieval.corpus            -> output/retrieval/corpus/{items.jsonl, frames/, crops/}
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import cv2

from retrieval import telemetry
from tracking import TrackParams, run_tracking, yolo_context

CLIPS_DIR = Path("vids and clips/VIRAT aerial/eval_clips")
EVAL_RUN = Path("output/eval/20261211-150747")
OUT = Path("output/retrieval/corpus")


def eval_run_dir(clip: str, eval_run: Path = EVAL_RUN) -> Path:
    """The YOLO->VLM (C) run folder of a clip; tolerates clips renamed after the eval run."""
    crun = eval_run / clip / "C_yolo_vlm"
    if not crun.exists():   # match on flight id + time range
        flight, rng = clip.split("_")[0] + "_" + clip.split("_")[1], clip.rsplit("_", 1)[-1]
        alt = list(eval_run.glob(f"{flight}_*_{rng}"))
        crun = alt[0] / "C_yolo_vlm" if alt else crun
    return crun


def caption_from(desc: dict) -> str:
    if not desc:
        return ""
    objs = "; ".join(" ".join(str(o.get(k, "")) for k in ("attributes", "type", "action", "location")).strip()
                     for o in desc.get("objects", []))
    parts = [desc.get("scene", ""), f"Objects: {objs}" if objs else "", desc.get("security_notes", "")]
    return ". ".join(p.strip().rstrip(".") for p in parts if p and p.strip()) + "."


def yolo_tags(res: dict, t: float) -> dict:
    f = min(res["frames"], key=lambda f: abs(f["t"] - t))
    dets = [d for d in f["dets"] if d.get("id") is not None]
    rules = sorted({e["rule"] for e in res["events"] if e["rule"] != "zone_intrusion" and abs(e["t"] - t) <= 1.0})
    return {
        "classes": sorted({d["cls"] for d in dets}),
        "colors": sorted({d["color"] for d in dets if d.get("color")}),
        "track_ids": [str(d["id"]) for d in dets],
        "rules_fired": rules,
        "n_person": sum(d["group"] == "person" for d in dets),
        "n_vehicle": sum(d["group"] == "vehicle" for d in dets),
        "n_dets": len(dets),
        "max_conf": round(max([d["conf"] for d in dets], default=0.0), 2),
        "yolo_text": yolo_context(res, t),
    }


def _telemetry_fields(recs, t_src: float) -> dict:
    r = telemetry.at(recs, t_src)
    if not r:
        return {"time_source": "none"}
    return {"utc_epoch": round(r["utc_us"] / 1e6, 3), "time_source": "klv",
            "lat": round(r.get("center_lat", 0), 6), "lon": round(r.get("center_lon", 0), 6),
            "uav_lat": round(r.get("lat", 0), 6), "uav_lon": round(r.get("lon", 0), 6),
            "alt_m": round(r.get("alt_m", 0), 1), "slant_m": round(r.get("slant_m", 0), 1),
            "hfov": round(r.get("hfov", 0), 2)}


def _crop(img, box, pad=0.5, min_side=64):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    side = max(min_side, w * (1 + 2 * pad), h * (1 + 2 * pad))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    return img[b:d, a:c]


def build_clip(clip_mp4: Path, out: Path = OUT, eval_run: Path = EVAL_RUN, crops_per_track: int = 3) -> list[dict]:
    clip = clip_mp4.stem
    label = json.loads(clip_mp4.with_suffix(".events.json").read_text())
    t0 = float(label["source"]["t0"])
    recs = telemetry.load(telemetry.original_mpg(label["source"]["video"]))

    res = run_tracking(clip_mp4, TrackParams())
    fps = cv2.VideoCapture(str(clip_mp4)).get(cv2.CAP_PROP_FPS) or 30.0
    dur = res["stats"]["duration_s"]

    # VLM-reviewed frames from the C (YOLO->VLM) eval run
    crun = eval_run_dir(clip, eval_run)
    vlm = [json.loads(l) for l in (crun / "descriptions.jsonl").read_text().splitlines() if l.strip()] \
        if (crun / "descriptions.jsonl").exists() else []
    trig = json.loads((crun / "tracking.json").read_text()).get("selection", {}).get("triggers", []) \
        if (crun / "tracking.json").exists() else []

    fdir, cdir = out / "frames" / clip, out / "crops" / clip
    fdir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)
    items = []

    def base(t):
        return {"clip": clip, "t": round(t, 2), "t_src": round(t0 + t, 2), "negative_clip": bool(label["negative"]),
                **_telemetry_fields(recs, t0 + t)}

    # --- frame items: VLM frames (exact) + 1 fps grid where no VLM frame is within 0.5 s
    for k in vlm:
        t = float(k["timestamp_s"])
        src = Path(k["path"].replace("\\", "/"))
        dst = fdir / f"vlm_{t:06.2f}.jpg"
        shutil.copyfile(src, dst)
        reasons = sorted({x["trigger"] for x in trig if abs(x["t"] - t) <= 1.5}) or ["heartbeat"]
        d = k.get("description") or {}
        items.append({**base(t), "kind": "frame", "path": str(dst).replace("\\", "/"), "vlm_reviewed": True,
                      "selection_reason": reasons, "vlm_risk": d.get("risk_hint", "none"),
                      "caption": caption_from(d), "caption_source": "vlm", **yolo_tags(res, t)})
    grid = [float(s) for s in range(int(dur)) if not any(abs(float(k["timestamp_s"]) - s) <= 0.5 for k in vlm)]

    # --- crops: best detections per valid track
    valid = {tr["id"]: tr for tr in res["tracks"]}
    per_track = {}
    for f in res["frames"]:
        for d in f["dets"]:
            if d.get("id") in valid and d["group"] in ("person", "vehicle"):
                per_track.setdefault(d["id"], []).append((d["conf"], f["t"], f["frame"], d))
    crop_jobs = []
    for tid, lst in per_track.items():
        chosen = []
        for conf, t, fr, d in sorted(lst, key=lambda x: -x[0]):
            if all(abs(t - c[1]) >= 2.0 for c in chosen):
                chosen.append((conf, t, fr, d))
            if len(chosen) == crops_per_track:
                break
        crop_jobs += chosen

    need = {round(s * fps): ("grid", s) for s in grid}
    by_frame = {}
    for job in crop_jobs:
        by_frame.setdefault(job[2], []).append(job)
    cap = cv2.VideoCapture(str(clip_mp4))
    idx = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if idx in need:
            s = need[idx][1]
            dst = fdir / f"grid_{s:06.2f}.jpg"
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            tags = yolo_tags(res, s)
            items.append({**base(s), "kind": "frame", "path": str(dst).replace("\\", "/"), "vlm_reviewed": False,
                          "selection_reason": ["none"], "vlm_risk": "unreviewed",
                          "caption": tags["yolo_text"], "caption_source": "yolo_template", **tags})
        for conf, t, fr, d in by_frame.get(idx, []):
            dst = cdir / f"trk{d['id']:04d}_{t:06.2f}.jpg"
            cv2.imwrite(str(dst), _crop(img, d["box"]), [cv2.IMWRITE_JPEG_QUALITY, 92])
            tr = valid[d["id"]]
            items.append({**base(t), "kind": "crop", "path": str(dst).replace("\\", "/"),
                          "track_id": str(d["id"]), "cls": d["cls"], "group": d["group"],
                          "color": tr.get("color") or "", "det_color": d.get("color") or "",
                          "conf": round(d["conf"], 2), "box": [int(v) for v in d["box"]]})
        idx += 1
    cap.release()
    items.sort(key=lambda x: (x["kind"], x["t"]))
    for it in items:
        it["id"] = stable_id(it)
    return items


def stable_id(it: dict) -> str:
    """Same content -> same id on every rebuild (safe Pinecone upserts, no stale duplicates)."""
    if it["kind"] == "crop":
        return f"{it['clip']}|crop|{it['track_id']}|{it['t']:06.2f}"
    return f"{it['clip']}|frame|{it['t']:06.2f}"


def build_all(out: Path = OUT) -> list[dict]:
    if out.exists():
        shutil.rmtree(out)
    items = []
    for mp4 in sorted(CLIPS_DIR.glob("*.mp4")):
        its = build_clip(mp4, out)
        print(f"{mp4.stem[:55]:55s} frames={sum(i['kind'] == 'frame' for i in its):3d} "
              f"vlm={sum(i.get('vlm_reviewed', False) for i in its):3d} crops={sum(i['kind'] == 'crop' for i in its):3d}",
              flush=True)
        items += its
    (out / "items.jsonl").write_text("\n".join(json.dumps(i) for i in items))
    return items


def load_items(out: Path = OUT) -> list[dict]:
    return [json.loads(l) for l in (out / "items.jsonl").read_text().splitlines() if l.strip()]


if __name__ == "__main__":
    build_all()
