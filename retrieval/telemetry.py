"""Real flight telemetry from VIRAT aerial .mpg files (MISB EG0104 KLV, ~30 packets/s).

Each packet: 16-byte universal key + BER length + list of (16-byte key, BER length, big-endian value).
Video time of a packet = its UTC timestamp minus the first packet's timestamp.
"""
from __future__ import annotations

import json
import struct
import subprocess
from bisect import bisect_left
from pathlib import Path

import imageio_ffmpeg

# last 8 bytes of each element key -> (field name, type)
FIELDS = {
    "0702010101050000": ("utc_us", "u64"),
    "0701020102040200": ("lat", "f64"),          # aircraft
    "0701020102060200": ("lon", "f64"),
    "0701020102020000": ("alt_m", "f32"),
    "0701100102000000": ("sensor_az", "f32"),
    "0701100103000000": ("sensor_el", "f32"),
    "0420020101080000": ("hfov", "f32"),
    "04200201010a0100": ("vfov", "f32"),
    "0701080101000000": ("slant_m", "f32"),
    "0701020103020000": ("center_lat", "f64"),   # ground point at the frame centre
    "0701020103040000": ("center_lon", "f64"),
    "0701020103070100": ("c1_lat", "f64"), "07010201030b0100": ("c1_lon", "f64"),
    "0701020103080100": ("c2_lat", "f64"), "07010201030c0100": ("c2_lon", "f64"),
    "0701020103090100": ("c3_lat", "f64"), "07010201030d0100": ("c3_lon", "f64"),
    "07010201030a0100": ("c4_lat", "f64"), "07010201030e0100": ("c4_lon", "f64"),
}
_FMT = {"u64": lambda v: int.from_bytes(v, "big"), "f64": lambda v: struct.unpack(">d", v)[0],
        "f32": lambda v: struct.unpack(">f", v)[0]}


def _ber(b: bytes, i: int) -> tuple[int, int]:
    n = b[i]
    i += 1
    if n < 0x80:
        return n, i
    k = n & 0x7F
    return int.from_bytes(b[i:i + k], "big"), i + k


def extract_klv(video: str | Path) -> bytes:
    """Raw KLV data stream of the video (empty bytes if it has none)."""
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video), "-map", "0:d:0", "-c", "copy",
           "-f", "data", "-"]
    r = subprocess.run(cmd, capture_output=True)
    return r.stdout if r.returncode == 0 else b""


def parse_klv(raw: bytes) -> list[dict]:
    recs, i = [], 0
    while i + 17 <= len(raw):
        if raw[i:i + 4] != b"\x06\x0e\x2b\x34":   # resync on the universal-key prefix
            i += 1
            continue
        L, j = _ber(raw, i + 16)
        body, i = raw[j:j + L], j + L
        rec, k = {}, 0
        while k + 17 <= len(body):
            key = body[k + 8:k + 16].hex()
            n, k = _ber(body, k + 16)
            v, k = body[k:k + n], k + n
            f = FIELDS.get(key)
            if f and len(v) == {"u64": 8, "f64": 8, "f32": 4}[f[1]]:
                rec[f[0]] = _FMT[f[1]](v)
        if "utc_us" in rec:
            recs.append(rec)
    if recs:
        t0 = recs[0]["utc_us"]
        for r in recs:
            r["t"] = (r["utc_us"] - t0) / 1e6
    return recs


def load(video: str | Path, cache_dir: str | Path = "output/retrieval/telemetry") -> list[dict]:
    """Parsed telemetry of a VIRAT .mpg, cached as JSON."""
    video = Path(video)
    cache = Path(cache_dir) / (video.stem + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    recs = parse_klv(extract_klv(video))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(recs))
    return recs


def at(recs: list[dict], t: float) -> dict | None:
    """Telemetry record nearest to video time t (seconds)."""
    if not recs:
        return None
    ts = [r["t"] for r in recs]
    i = bisect_left(ts, t)
    cand = [c for c in (i - 1, i) if 0 <= c < len(recs)]
    return recs[min(cand, key=lambda c: abs(ts[c] - t))]


def original_mpg(source_video: str) -> Path:
    """eval-clip label 'source.video' (…_h264.mp4) -> the original VIRAT .mpg that carries the KLV."""
    p = Path(source_video.replace("\\", "/"))
    return p.with_name(p.name.replace("_h264.mp4", ".mpg"))
