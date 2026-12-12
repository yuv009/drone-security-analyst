"""Detection + tracking + deterministic security rules (no VLM).

Per analysed frame: YOLO detects objects -> BoT-SORT links them into tracks (stable IDs across
frames, with camera-motion compensation). From the tracks we compute, with plain rules:
  - zone intrusion : a person/vehicle track enters the zone of interest
  - loitering      : a person stays inside the zone for >= loiter_s seconds
  - crowd          : >= crowd_n persons visible at the same time
Everything is kept per frame so the UI can show exactly what was detected and why a rule fired.
If the video has VisDrone ground-truth counts (<name>.counts.json), counting error is measured.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from detector import PERSON, VEHICLE, load_model


@dataclass
class TrackParams:
    model: str = "visdrone-yolo26n"
    imgsz: int = 640                            # 640 / conf 0.25 / no tiles measured best (see process logs comparison)
    conf: float = 0.25
    tiles: int = 1                              # tile grid n×n; 0 = auto (by frame size), 1 = off
    tile_overlap: float = 0.2
    analysis_fps: float = 5.0
    zone: tuple = (0.25, 0.25, 0.75, 0.75)     # x0, y0, x1, y1 as fractions of the frame
    loiter_s: float = 10.0
    crowd_n: int = 15
    min_track_frames: int = 3                   # ignore tracks seen fewer times (flicker)
    bad_colors: tuple = ("red", "orange", "yellow", "blue", "other")   # vehicle colours NOT okay on a military base
    min_color_votes: int = 3                    # frames a track must show that colour before the rule fires
    rules: tuple = ("new_person", "loitering", "crowd", "civilian_vehicle")   # enabled rules (set by commander.py)


def group(cls_name: str) -> str:
    return "person" if cls_name in PERSON else "vehicle" if cls_name in VEHICLE else "other"


COLORS = ["military_green", "tan", "red", "orange", "yellow", "blue", "white", "grey", "black", "other"]


def box_color(img, box) -> str:
    """Dominant colour of the central part of a box (plain pixel statistics, ~1 ms, no model).
    Olive / dark green counts as military green. Low-saturation pixels give white/grey/black,
    which are ambiguous (shadows, glare), so they are kept separate from the 'bright' colours."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    crop = img[int(y0 + .25 * h):int(y1 - .25 * h) + 1, int(x0 + .25 * w):int(x1 - .25 * w) + 1]
    if crop.size == 0:
        return "other"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    col = S >= 70
    if col.mean() < 0.4:                                  # mostly unsaturated -> achromatic
        v = np.median(V)
        return "white" if v > 170 else "black" if v < 60 else "grey"
    h_, s_, v_ = np.median(H[col]), np.median(S[col]), np.median(V[col])
    if h_ < 8 or h_ >= 165:
        return "red"
    if h_ < 18:
        return "tan" if s_ < 130 and v_ < 170 else "orange"
    if h_ < 34:
        return "military_green" if v_ < 140 or s_ < 110 else "yellow"     # olive vs bright yellow
    if h_ < 85:
        return "military_green"
    if h_ < 130:
        return "blue"
    return "other"


def _in_zone(box, zone, w, h):
    cx, cy = (box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h
    return zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]


class _Dets:
    """Detections as numpy arrays, in the interface BoT-SORT expects (conf, cls, xywh, xyxy, bool indexing)."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = xyxy, conf, cls
        self.xywh = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2,
                              xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], 1) if len(xyxy) else xyxy

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, m):
        return _Dets(self.xyxy[m], self.conf[m], self.cls[m])

    def scaled(self, s):
        return _Dets(self.xyxy * s, self.conf, self.cls)


def auto_tiles(W: int, imgsz: int) -> int:
    """Tile only when tiles would still be at least ~detector-input sized (no point upscaling small tiles)."""
    return max(1, min(3, round(W / (imgsz * 1.2))))


def tile_grid(W, H, n, overlap):
    if n <= 1:
        return []
    tw, th = W / (n - (n - 1) * overlap), H / (n - (n - 1) * overlap)
    sx, sy = tw * (1 - overlap), th * (1 - overlap)
    return [(int(i * sx), int(j * sy), int(min(W, i * sx + tw)), int(min(H, j * sy + th)))
            for j in range(n) for i in range(n)]


def detect_frame(model, img, p, floor: float):
    """Full-frame detection (+ tiled detection for small objects), merged with class-wise NMS."""
    import torch
    from torchvision.ops import batched_nms
    H, W = img.shape[:2]
    n = p.tiles or auto_tiles(W, p.imgsz)
    r = model.predict(img, imgsz=p.imgsz, conf=floor, verbose=False)[0].boxes.cpu().numpy()
    xyxy, conf, cls = [r.xyxy], [r.conf], [r.cls]
    tiles = tile_grid(W, H, n, p.tile_overlap)
    if tiles:
        crops = [img[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles]
        for (x0, y0, x1, y1), res in zip(tiles, model.predict(crops, imgsz=p.imgsz, conf=floor, verbose=False)):
            b = res.boxes.cpu().numpy()
            if not len(b):
                continue
            bx = b.xyxy + np.array([x0, y0, x0, y0], dtype=np.float32)
            # drop boxes cut by an INNER tile edge: the neighbouring tile (overlap) or full frame sees them whole
            m = 4
            cut = (((b.xyxy[:, 0] <= m) & (x0 > 0)) | ((b.xyxy[:, 1] <= m) & (y0 > 0)) |
                   ((b.xyxy[:, 2] >= (x1 - x0) - m) & (x1 < W)) | ((b.xyxy[:, 3] >= (y1 - y0) - m) & (y1 < H)))
            keep = ~cut
            xyxy.append(bx[keep]), conf.append(b.conf[keep]), cls.append(b.cls[keep])
    xyxy, conf, cls = np.concatenate(xyxy), np.concatenate(conf), np.concatenate(cls)
    if tiles and len(conf):
        k = batched_nms(torch.from_numpy(xyxy).float(), torch.from_numpy(conf).float(),
                        torch.from_numpy(cls).long(), 0.5).numpy()
        xyxy, conf, cls = xyxy[k], conf[k], cls[k]
    return _Dets(xyxy.astype(np.float32), conf.astype(np.float32), cls.astype(np.float32)), n


def _new_tracker(p):
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml
    cfg = YAML.load(check_yaml("botsort.yaml"))
    cfg["track_high_thresh"] = p.conf
    cfg["new_track_thresh"] = p.conf
    cfg["track_buffer"] = max(5, int(3 * p.analysis_fps))      # keep lost tracks ~3 s
    return BOTSORT(IterableSimpleNamespace(**cfg))


def run_tracking(video, p: TrackParams = TrackParams(), on_progress=None) -> dict:
    model = load_model(p.model)
    tracker = _new_tracker(p)
    cap = cv2.VideoCapture(str(video))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(native / p.analysis_fps))
    gmc_scale = min(1.0, 960 / max(W, 1))            # camera-motion estimate on a <=960px copy (speed)

    frames, idx, t_det, t_trk, n_tiles = [], 0, 0.0, 0.0, 1
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            # 1) detect EVERYTHING (low floor so the tracker's 2nd stage can use weak boxes)
            c0 = time.perf_counter()
            boxes, n_tiles = detect_frame(model, img, p, floor=min(p.conf, 0.1))
            t_det += time.perf_counter() - c0
            # 2) track: BoT-SORT links detections across frames; returns the detection index it matched
            c1 = time.perf_counter()
            ids = {}
            if len(boxes):
                small = cv2.resize(img, None, fx=gmc_scale, fy=gmc_scale) if gmc_scale < 1 else img
                for row in tracker.update(boxes.scaled(gmc_scale), small):
                    ids[int(row[7])] = int(row[4])
            t_trk += time.perf_counter() - c1
            dets = []
            for k in range(len(boxes)):
                name = model.names[int(boxes.cls[k])]
                conf = float(boxes.conf[k])
                if name == "others" or conf < p.conf:
                    continue
                det = {"id": ids.get(k), "cls": name, "group": group(name), "conf": round(conf, 2),
                       "box": [round(float(v)) for v in boxes.xyxy[k]]}
                if det["group"] == "vehicle":
                    det["color"] = box_color(img, det["box"])
                dets.append(det)
            frames.append({"t": round(idx / native, 2), "frame": idx, "dets": dets})
            if on_progress and total:
                n = len(frames)
                on_progress(min(idx / total, 1.0), {"t": frames[-1]["t"], "analysed": n, "dets": len(dets),
                                                    "tracked": sum(d["id"] is not None for d in dets),
                                                    "ms": round(1000 * (t_det + t_trk) / n)})
        idx += 1
    cap.release()
    duration = idx / native
    dt = step / native

    # ---- tracks
    tracks = defaultdict(lambda: {"cls": Counter(), "times": [], "centers": [], "zone_frames": 0,
                                  "colors": Counter(), "color_t": {}})
    for f in frames:
        for d in f["dets"]:
            if d["id"] is None:
                continue
            tr = tracks[d["id"]]
            tr["cls"][d["cls"]] += 1
            tr["times"].append(f["t"])
            x0, y0, x1, y1 = d["box"]
            tr["centers"].append(((x0 + x1) / 2, (y0 + y1) / 2))
            tr["zone_frames"] += _in_zone(d["box"], p.zone, W, H)
            if d.get("color"):
                tr["colors"][d["color"]] += 1
                if tr["colors"][d["color"]] == p.min_color_votes:
                    tr["color_t"][d["color"]] = f["t"]       # time the colour became certain
    track_rows = []
    for tid, tr in tracks.items():
        if len(tr["times"]) < p.min_track_frames:
            continue
        cls = tr["cls"].most_common(1)[0][0]
        c = tr["centers"]
        dist = sum(((c[i][0] - c[i - 1][0]) ** 2 + (c[i][1] - c[i - 1][1]) ** 2) ** 0.5 for i in range(1, len(c)))
        track_rows.append({"id": tid, "class": cls, "group": group(cls), "first_s": tr["times"][0],
                           "last_s": tr["times"][-1], "seen_s": round(len(tr["times"]) * dt, 1),
                           "in_zone_s": round(tr["zone_frames"] * dt, 1),
                           "moved_px": round(dist), "frames": len(tr["times"]),
                           "color": tr["colors"].most_common(1)[0][0] if tr["colors"] else None,
                           "color_share": round(tr["colors"].most_common(1)[0][1] / sum(tr["colors"].values()), 2)
                                          if tr["colors"] else None,
                           "_color_t": tr["color_t"]})
    valid = {r["id"] for r in track_rows}
    track_rows.sort(key=lambda r: r["first_s"])

    # ---- rules
    events = []
    entered, zone_run = {}, defaultdict(float)
    loiter_fired = set()
    crowd_on = None
    for f in frames:
        persons = [d for d in f["dets"] if d["group"] == "person"]
        for d in f["dets"]:
            if d["id"] not in valid or d["group"] == "other":
                continue
            if _in_zone(d["box"], p.zone, W, H):
                if d["id"] not in entered:
                    entered[d["id"]] = f["t"]
                    events.append({"rule": "zone_intrusion", "t": f["t"], "track": d["id"], "class": d["cls"],
                                   "detail": f"{d['cls']} #{d['id']} entered the zone of interest"})
                zone_run[d["id"]] += dt
                if d["group"] == "person" and zone_run[d["id"]] >= p.loiter_s and d["id"] not in loiter_fired:
                    loiter_fired.add(d["id"])
                    events.append({"rule": "loitering", "t": f["t"], "track": d["id"], "class": d["cls"],
                                   "detail": f"{d['cls']} #{d['id']} inside the zone for {zone_run[d['id']]:.0f}s "
                                             f"(limit {p.loiter_s:g}s)"})
        if len(persons) >= p.crowd_n and crowd_on is None:
            crowd_on = f["t"]
            events.append({"rule": "crowd", "t": f["t"], "track": None, "class": "person",
                           "detail": f"{len(persons)} persons visible (limit {p.crowd_n})"})
        elif len(persons) < p.crowd_n:
            crowd_on = None
    for r in track_rows:                                   # civilian-coloured vehicle on a military base
        c = r["color"]
        if r["group"] == "vehicle" and c in p.bad_colors and c in r["_color_t"]:
            events.append({"rule": "civilian_vehicle", "t": r["_color_t"][c], "track": r["id"], "class": r["class"],
                           "detail": f"{c} {r['class']} #{r['id']} — not a military colour "
                                     f"({int(100 * r['color_share'])}% of sightings)"})
    for r in track_rows:
        r.pop("_color_t", None)
    events.sort(key=lambda e: e["t"])

    # ---- counts per frame (+ ground truth if available)
    gt_path = Path(video).with_suffix(".counts.json")
    gt = json.loads(gt_path.read_text())["per_frame"] if gt_path.exists() else None
    counts, err_p, err_v = [], [], []
    for f in frames:
        g = Counter(d["group"] for d in f["dets"])
        row = {"t": f["t"], "persons": g["person"], "vehicles": g["vehicle"]}
        if gt and f["frame"] < len(gt):
            gf = gt[f["frame"]]
            row["gt_persons"] = sum(v for k, v in gf.items() if k in PERSON)
            row["gt_vehicles"] = sum(v for k, v in gf.items() if k in VEHICLE)
            err_p.append(abs(row["persons"] - row["gt_persons"]))
            err_v.append(abs(row["vehicles"] - row["gt_vehicles"]))
        counts.append(row)

    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
    stats = {
        "duration_s": round(duration, 2), "analysed_frames": len(frames),
        "ms_per_frame": round(1000 * (t_det + t_trk) / max(1, len(frames))),
        "ms_detect": round(1000 * t_det / max(1, len(frames))), "ms_track": round(1000 * t_trk / max(1, len(frames))),
        "realtime_factor": round(duration / max(t_det + t_trk, 1e-6), 2),
        "tracks": len(track_rows),
        "person_tracks": sum(r["group"] == "person" for r in track_rows),
        "vehicle_tracks": sum(r["group"] == "vehicle" for r in track_rows),
        "mean_persons": mean([c["persons"] for c in counts]), "mean_vehicles": mean([c["vehicles"] for c in counts]),
        "events": len(events), "events_by_rule": dict(Counter(e["rule"] for e in events)),
        "tiles_used": n_tiles,
        "gt_available": gt is not None,
        "count_mae_persons": mean(err_p), "count_mae_vehicles": mean(err_v),
        "gt_mean_persons": mean([c["gt_persons"] for c in counts if "gt_persons" in c]),
        "gt_mean_vehicles": mean([c["gt_vehicles"] for c in counts if "gt_vehicles" in c]),
    }
    return {"video": str(video), "params": asdict(p), "size": [W, H], "frames": frames,
            "tracks": track_rows, "events": events, "counts": counts, "stats": stats}


def draw(img, frame_rec, res, trail_s=2.0, highlight=None):
    """Frame with zone, boxes + IDs, and short trails of each track."""
    W, H = res["size"]
    z = res["params"]["zone"]
    out = img.copy()
    cv2.rectangle(out, (int(z[0] * W), int(z[1] * H)), (int(z[2] * W), int(z[3] * H)), (0, 168, 0), 2)
    t = frame_rec["t"]
    hist = defaultdict(list)
    for f in res["frames"]:
        if t - trail_s <= f["t"] <= t:
            for d in f["dets"]:
                if d["id"] is not None:
                    b = d["box"]
                    hist[d["id"]].append((int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)))
    col = {"person": (237, 140, 51), "vehicle": (36, 102, 231), "other": (150, 150, 150)}   # BGR: blue, orange
    lw = max(1, W // 900)
    for d in frame_rec["dets"]:
        c = col[d["group"]]
        x0, y0, x1, y1 = d["box"]
        thick = lw + 2 if highlight is not None and d["id"] == highlight else lw
        cv2.rectangle(out, (x0, y0), (x1, y1), c, thick)
        if d["id"] is not None:
            cv2.putText(out, f"#{d['id']}", (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35 + W / 4000, c, lw)
            pts = hist.get(d["id"], [])
            max_jump = 0.06 * W                     # longer jumps = ID switch, not real movement
            for a, b in zip(pts, pts[1:]):
                if ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 <= max_jump:
                    cv2.line(out, a, b, c, lw)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- use the tracker as the VLM filter
TRIGGERS = {
    "new_person": "a new person track appears",
    "new_vehicle": "a new vehicle track appears",
    "zone_intrusion": "rule: something enters the zone",
    "loitering": "rule: person stays in the zone too long",
    "crowd": "rule: too many people at once",
    "civilian_vehicle": "rule: vehicle with a non-military colour (red, yellow, blue…)",
}


def vlm_selection(res: dict, triggers=("new_person", "loitering", "crowd"),
                  vlm_interval_s: float = 2.0, pad_s: float = 1.0, heartbeat_s: float = 30.0) -> dict:
    """Decide which moments go to the VLM based on tracker triggers (not raw motion)."""
    duration = res["stats"]["duration_s"]
    trig = []
    for tr in res["tracks"]:
        if tr["group"] == "person" and "new_person" in triggers:
            trig.append({"t": tr["first_s"], "trigger": "new_person", "detail": f"{tr['class']} #{tr['id']} appears"})
        if tr["group"] == "vehicle" and "new_vehicle" in triggers:
            trig.append({"t": tr["first_s"], "trigger": "new_vehicle", "detail": f"{tr['class']} #{tr['id']} appears"})
    for e in res["events"]:
        if e["rule"] in triggers:
            trig.append({"t": e["t"], "trigger": e["rule"], "detail": e["detail"]})
    trig.sort(key=lambda x: x["t"])

    windows = []
    for x in trig:                                   # each trigger opens a short window, merged if overlapping
        s, e = max(0.0, x["t"] - pad_s), min(duration, x["t"] + pad_s)
        if windows and s <= windows[-1]["end"] + vlm_interval_s:
            windows[-1]["end"] = max(windows[-1]["end"], e)
            windows[-1]["triggers"] += 1
        else:
            windows.append({"start": round(s, 2), "end": round(e, 2), "triggers": 1})
    selected = []
    for w in windows:
        t = w["start"]
        while t <= w["end"] + 1e-6:
            selected.append({"t": round(t, 2), "reason": "trigger"})
            t += vlm_interval_s
    if heartbeat_s > 0:
        t = 0.0
        while t < duration:
            if not any(w["start"] <= t <= w["end"] for w in windows):
                selected.append({"t": round(t, 2), "reason": "heartbeat"})
            t += heartbeat_s
    selected.sort(key=lambda x: x["t"])
    baseline = int(duration // vlm_interval_s) + 1
    return {"triggers": trig, "windows": windows, "selected": selected,
            "stats": {"vlm_frames": len(selected), "baseline_frames": baseline,
                      "saving_pct": round(100 * (1 - len(selected) / max(1, baseline)), 1),
                      "triggers": len(trig), "windows": len(windows),
                      "window_time_pct": round(100 * sum(w["end"] - w["start"] for w in windows) / max(duration, 1e-6), 1),
                      "by_trigger": dict(Counter(x["trigger"] for x in trig))}}


def yolo_context(res: dict, t: float, rule_window_s: float = 1.0) -> str:
    """Short text of what the detector saw at time t (nearest analysed frame) + rules firing nearby."""
    if not res["frames"]:
        return ""
    f = min(res["frames"], key=lambda f: abs(f["t"] - t))
    seen = [d for d in f["dets"] if d.get("id") is not None]
    c = Counter(d["cls"] for d in seen)
    parts = []
    for k, n in c.most_common():
        cols = Counter(d.get("color") for d in seen if d["cls"] == k and d.get("color"))
        parts.append(f"{n} {k}" + (f" ({', '.join(f'{m} {x}' for x, m in cols.most_common())})" if cols else ""))
    txt = ", ".join(parts) or "nothing"
    rules = [e["detail"] for e in res["events"] if e["rule"] != "zone_intrusion" and abs(e["t"] - t) <= rule_window_s]
    return txt + (f"; rule fired: {'; '.join(rules)}" if rules else "")
