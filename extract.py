"""Step 1a: video -> keyframes.

Samples the video at a fixed rate (default 1 frame/sec) instead of keeping all
~30 fps, then drops frames that look almost the same as the last kept frame.
Both steps cut the number of (slow, rate-limited) VLM calls later.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Keyframe:
    frame_id: int          # sequence number among kept frames (used to restore order after async)
    source_index: int      # frame number in the original video
    timestamp_s: float     # seconds from video start
    path: str              # saved JPEG
    change_score: float    # % of pixels that changed vs the previous kept frame


def _signature(frame: np.ndarray) -> np.ndarray:
    """Tiny blurred grayscale thumbnail: cheap to compare, ignores noise."""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def extract_keyframes(
    video_path: str | Path,
    out_dir: str | Path,
    sample_fps: float = 1.0,
    change_threshold: float = 0.5,
    max_gap_s: float = 10.0,
    max_width: int = 1024,
) -> list[Keyframe]:
    """Sample `sample_fps` frames/sec; keep a frame if at least `change_threshold`
    percent of its pixels changed noticeably, or if `max_gap_s` passed since the
    last kept frame (so a static scene is still checked now and then).

    We measure the *share of pixels that changed* rather than the average change,
    because in aerial footage people and cars are small: a person walking in
    changes ~1% of the image, which an average would wash out."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(native_fps / sample_fps))

    kept: list[Keyframe] = []
    last_sig, last_t = None, -1e9
    idx = 0
    while True:
        ok = cap.grab()                      # grab is cheaper than read for skipped frames
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            t = idx / native_fps
            sig = _signature(frame)
            if last_sig is None:
                score = 100.0
            else:
                changed = cv2.absdiff(sig, last_sig) > 25          # per-pixel "really changed"
                score = 100.0 * float(changed.mean())
            if score >= change_threshold or (t - last_t) >= max_gap_s:
                if frame.shape[1] > max_width:   # smaller images = fewer VLM tokens
                    h = int(frame.shape[0] * max_width / frame.shape[1])
                    frame = cv2.resize(frame, (max_width, h), interpolation=cv2.INTER_AREA)
                fid = len(kept)
                path = out_dir / f"frame_{fid:05d}.jpg"
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                kept.append(Keyframe(fid, idx, round(t, 2), str(path), round(score, 2)))
                last_sig, last_t = sig, t
        idx += 1
    cap.release()

    (out_dir / "keyframes.json").write_text(json.dumps([asdict(k) for k in kept], indent=2))
    return kept


def extract_at_times(video_path: str | Path, out_dir: str | Path, picks: list[dict],
                     max_width: int = 1024) -> list[Keyframe]:
    """Save frames at chosen timestamps (picks = [{"t": seconds, "reason": ...}, ...]),
    e.g. the moments the object tracker selected for the VLM."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    wanted = sorted({min(total - 1, round(p["t"] * native_fps)) for p in picks})
    kept, idx, wi = [], 0, 0
    while wi < len(wanted):
        if not cap.grab():
            break
        if idx == wanted[wi]:
            ok, frame = cap.retrieve()
            if not ok:
                break
            if frame.shape[1] > max_width:
                h = int(frame.shape[0] * max_width / frame.shape[1])
                frame = cv2.resize(frame, (max_width, h), interpolation=cv2.INTER_AREA)
            fid = len(kept)
            path = out_dir / f"frame_{fid:05d}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            kept.append(Keyframe(fid, idx, round(idx / native_fps, 2), str(path), 0.0))
            wi += 1
        idx += 1
    cap.release()
    (out_dir / "keyframes.json").write_text(json.dumps([asdict(k) for k in kept], indent=2))
    return kept
