"""Helpers shared by the Streamlit pages: folders, runs, and video editing (OpenCV)."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

from convert import FFMPEG, SUFFIX, VIDEO_EXT, converted_path, to_browser_mp4

LIBRARY = Path("vids and clips")                      # the one video library shown in the app
UPLOADS = LIBRARY / "uploads"                         # new uploads + playground clips go inside it
RUNS = Path("output/runs")
RISK_ICON = {"none": "⚪", "low": "🟢", "medium": "🟠", "high": "🔴"}


# ---------------------------------------------------------------- video library
def _natural(p: Path):
    """Sort 'clip_2' before 'clip_10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


def _is_video(name: str) -> bool:
    return Path(name).suffix.lower() in VIDEO_EXT and not name.endswith(".raw.mp4")


def list_video_folders() -> list[Path]:
    """Every folder in the library that directly contains videos (os.walk: fast on 30k+ files)."""
    UPLOADS.mkdir(parents=True, exist_ok=True)
    out = [Path(root) for root, _, files in os.walk(LIBRARY) if any(_is_video(f) for f in files)]
    return sorted(out, key=_natural)


def videos_in(folder) -> list[Path]:
    """Videos directly inside `folder`; an original is hidden once its _h264 copy exists."""
    folder = Path(folder)
    vids = [folder / f for f in os.listdir(folder) if _is_video(f) and (folder / f).is_file()]
    vids = [v for v in vids if v.stem.endswith(SUFFIX) or not converted_path(v).exists()]
    return sorted(vids, key=_natural)


def list_runs() -> list[Path]:
    """Every folder under output/ that holds a descriptions.jsonl, newest first."""
    return sorted((p.parent for p in Path("output").rglob("descriptions.jsonl")),
                  key=lambda p: p.stat().st_mtime, reverse=True)


def new_run_dir(video: Path) -> Path:
    return RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}_{video.stem}"


def load_run(run_dir: Path) -> tuple[list[dict], dict]:
    rows = [json.loads(l) for l in (run_dir / "descriptions.jsonl").read_text().splitlines() if l.strip()]
    meta_p = run_dir / "meta.json"
    return rows, (json.loads(meta_p.read_text()) if meta_p.exists() else {})


# ---------------------------------------------------------------- video
def video_info(path) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {"fps": fps, "frames": n, "duration": n / fps,
            "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return info


def read_frame(path, t: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def crop_box(w: int, h: int, crop: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """crop = (x, y, width, height) as fractions 0-1 -> pixel box (x0, y0, x1, y1)."""
    x, y, cw, ch = crop
    x0, y0 = int(x * w), int(y * h)
    return x0, y0, max(x0 + 2, min(w, int((x + cw) * w))), max(y0 + 2, min(h, int((y + ch) * h)))


def transform(frame, crop, scale=1.0, brightness=1.0, blur=0):
    """Apply the playground edits to one BGR frame."""
    x0, y0, x1, y1 = crop_box(frame.shape[1], frame.shape[0], crop)
    out = frame[y0:y1, x0:x1]
    if scale != 1.0:
        out = cv2.resize(out, (max(2, int(out.shape[1] * scale)) // 2 * 2,
                               max(2, int(out.shape[0] * scale)) // 2 * 2), interpolation=cv2.INTER_AREA)
    if brightness != 1.0:                               # < 1 simulates dusk / night
        out = cv2.convertScaleAbs(out, alpha=brightness, beta=0)
    if blur:                                            # simulates haze / poor focus
        k = blur * 2 + 1
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def preview_with_box(frame, crop) -> np.ndarray:
    """Original frame (RGB) with the crop area outlined."""
    img = frame.copy()
    x0, y0, x1, y1 = crop_box(img.shape[1], img.shape[0], crop)
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 220, 255), max(2, img.shape[1] // 300))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def make_clip(src, dst, t0, t1, crop, scale=1.0, brightness=1.0, blur=0, on_progress=None) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".raw.mp4")
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    total = max(1, int((t1 - t0) * fps))
    writer = None
    for i in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        out = transform(frame, crop, scale, brightness, blur)
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (out.shape[1], out.shape[0]))
        writer.write(out)
        if on_progress and i % 10 == 0:
            on_progress(i / total)
    cap.release()
    if writer:
        writer.release()
    return _finalize(tmp, dst)


def _finalize(tmp: Path, dst: Path) -> Path:
    """OpenCV can only write mp4v, which Chrome won't play -> re-encode to H.264."""
    to_browser_mp4(tmp, dst, overwrite=True)
    tmp.unlink(missing_ok=True)
    return dst


def trim_clip(src, dst, t0: float, t1: float) -> Path:
    """Cut [t0, t1] seconds out of src with ffmpeg -> browser-ready H.264 MP4 (frame-accurate)."""
    import subprocess
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{t0:.3f}", "-i", str(src),
           "-t", f"{t1 - t0:.3f}", "-map", "0:v:0", "-map", "0:a:0?",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:a", "aac", "-movflags", "+faststart", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg trim failed: {r.stderr.strip()[-300:]}")
    return dst


def make_synthetic_clip(dst, seconds=30, fps=10, w=960, h=540) -> Path:
    """Fake top-down property scene so the pipeline can be tried without real footage:
    a house, driveway, gate and fence; a car arrives, a person walks to the fence and lingers."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(0)
    base = np.full((h, w, 3), (60, 120, 70), np.uint8)                     # grass
    base = cv2.add(base, rng.integers(0, 20, (h, w, 3), dtype=np.uint8))
    cv2.rectangle(base, (600, 80), (880, 300), (90, 90, 150), -1)          # house roof
    cv2.rectangle(base, (430, 300), (520, h), (150, 150, 150), -1)         # driveway
    cv2.rectangle(base, (0, h - 40), (w, h - 30), (40, 70, 100), -1)       # fence
    cv2.rectangle(base, (420, h - 45), (530, h - 25), (30, 30, 200), -1)   # gate
    cv2.putText(base, "GATE", (440, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    for i in range(seconds * fps):
        t = i / fps
        f = base.copy()
        if t > 5:                                                          # car drives up the driveway
            y = int(min(320, h - 60 - (t - 5) * 40))
            cv2.rectangle(f, (450, y), (500, y + 80), (200, 60, 30), -1)
        if t > 12:                                                         # person walks to the fence and lingers
            x = int(min(250, 50 + (t - 12) * 25))
            cv2.circle(f, (x, h - 70), 9, (40, 200, 230), -1)
        writer.write(f)
    writer.release()
    return _finalize(tmp, dst)
