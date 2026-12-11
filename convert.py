"""Convert any video into the format every browser (Chrome included) can play:
MP4 container + H.264 video + yuv420p pixels + 'faststart' (playable while loading).

Uses the ffmpeg binary bundled with the imageio-ffmpeg pip package (no system install).

CLI:
  python convert.py "vids and clips"            # every video in a folder (recursive)
  python convert.py some.mov other.mkv          # specific files
Output goes next to the source as <name>_h264.mp4; files already browser-ready are skipped.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".wmv", ".flv",
             ".mpg", ".mpeg", ".3gp", ".ts", ".mts"}
SUFFIX = "_h264"


def probe(path) -> dict:
    """Read codec + pixel format of the first video stream from ffmpeg's banner."""
    err = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)],
                         capture_output=True, text=True, errors="replace").stderr
    m = re.search(r"Video: (\w+)[^,]*, (\w+)", err)
    return {"codec": m.group(1) if m else None, "pix_fmt": m.group(2) if m else None}


def is_browser_ready(path) -> bool:
    p = Path(path)
    info = probe(p)
    return p.suffix.lower() == ".mp4" and info["codec"] == "h264" and info["pix_fmt"] == "yuv420p"


def converted_path(src) -> Path:
    src = Path(src)
    return src.with_name(f"{src.stem}{SUFFIX}.mp4")


def to_browser_mp4(src, dst=None, overwrite=False) -> Path:
    """Return a browser-playable version of `src` (src itself if it already is one)."""
    src = Path(src)
    if dst is None and is_browser_ready(src):
        return src
    dst = Path(dst) if dst else converted_path(src)
    if dst.exists() and not overwrite:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-map", "0:v:0", "-map", "0:a:0?",                       # first video (+ audio if any)
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p",
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",               # H.264 needs even dimensions
           "-c:a", "aac", "-movflags", "+faststart", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {src}: {r.stderr.strip()[-400:]}")
    return dst


def find_videos(folder) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*")
                  if p.suffix.lower() in VIDEO_EXT and not p.stem.endswith(SUFFIX))


if __name__ == "__main__":
    targets = []
    for arg in sys.argv[1:] or ["."]:
        p = Path(arg)
        targets += find_videos(p) if p.is_dir() else [p]
    for src in targets:
        info = probe(src)
        if is_browser_ready(src):
            print(f"ok      {src}  ({info['codec']})")
            continue
        out = to_browser_mp4(src)
        print(f"convert {src}  ({info['codec']}) -> {out}")
