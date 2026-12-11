"""Shared helpers for the production app."""
import json
import os
from pathlib import Path

import cv2
import httpx
import streamlit as st

PROD_RUNS = Path("output/prod_runs")
SEV_ICON = {"high": "🔴", "medium": "🟠", "low": "🟡", "none": "⚪"}
SEV_ORDER = {"high": 0, "medium": 1, "low": 2, "none": 3}
KIND_NAME = {"civilian_vehicle": "Civilian vehicle on base", "vlm_risk": "Suspicious activity (AI review)",
             "loitering": "Loitering", "crowd": "Crowd", "zone_intrusion": "Zone intrusion"}
C_PERSON, C_VEHICLE = (237, 140, 51), (36, 102, 231)          # BGR of #338ced / #e76624


def load_secrets():
    """Copy keys from .streamlit/secrets.toml (local) / Space secrets into env, if present."""
    try:
        for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "PINECONE_API_KEY", "GEMINI_MODEL", "GROQ_MODEL"):
            if k in st.secrets and not os.environ.get(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:                                     # no secrets file -> fine
        pass


def fmt_t(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def boxed(path, dets, size):
    img = cv2.imread(str(path))
    if img is None:
        return None
    s = img.shape[1] / size[0]
    for d in dets or []:
        x0, y0, x1, y1 = (int(v * s) for v in d["box"])
        c = C_PERSON if d["group"] == "person" else C_VEHICLE
        cv2.rectangle(img, (x0, y0), (x1, y1), c, 2)
        lab = f"{d.get('color', '') + ' ' if d.get('color') else ''}{d['cls']}"
        cv2.putText(img, lab, (x0, max(10, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_run(run: Path) -> dict:
    j = lambda p: json.loads((run / p).read_text()) if (run / p).exists() else None
    kfs = {k["frame_id"]: k for k in (j("frames/keyframes.json") or [])}
    for k in kfs.values():                    # runs made on Windows store backslash paths; make them portable
        k["path"] = str(run / "frames" / Path(k["path"].replace("\\", "/")).name)
    desc = {}
    if (run / "descriptions.jsonl").exists():
        for line in (run / "descriptions.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                desc[r["frame_id"]] = r
    meta = j("meta.json") or {}
    if meta.get("video"):
        meta["video"] = meta["video"].replace("\\", "/")
    return {"dir": run, "meta": meta, "tracking": j("tracking.json") or {},
            "alerts": j("alerts.json") or {"alerts": [], "dismissed": []}, "kfs": kfs, "desc": desc,
            "summary": j("summary.json") or {}}


def summarize_patrol(run: dict, mission: str) -> dict:
    """One-sentence summary + short paragraph from alerts and captions (Gemini text call; rule fallback)."""
    al = sorted(run["alerts"]["alerts"], key=lambda a: (SEV_ORDER[a["severity"]], a["t"]))
    caps = [f"t={d['timestamp_s']:.0f}s risk={d['description'].get('risk_hint')}: {d['description'].get('scene', '')}; "
            f"{d['description'].get('security_notes', '')}" for d in run["desc"].values() if d.get("description")]
    alert_txt = [f"{a['severity']} {a['kind']} at {a['t']:.0f}s: {a['detail'][:150]}" for a in al]
    fallback = {"one_line": (f"{len(al)} alert(s): " + ", ".join(f"{a['severity']} {KIND_NAME.get(a['kind'], a['kind'])}"
                                                                 for a in al[:3])) if al else "No security alerts in this footage.",
                "paragraph": ""}
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return fallback
    prompt = (f"Mission: {mission}\n\nAlerts:\n" + ("\n".join(alert_txt) or "none") + "\n\nFrame notes:\n" +
              "\n".join(caps[:60]) + "\n\nWrite JSON {\"one_line\": one sentence (max 25 words) summarising what "
              "happened in this drone footage from a security point of view, \"paragraph\": 2-3 sentences for the "
              "security officer with the most important events and times}.")
    model = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
    try:
        r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                       json={"contents": [{"parts": [{"text": prompt}]}],
                             "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2}},
                       headers={"x-goog-api-key": key}, timeout=60)
        r.raise_for_status()
        out = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
        return {"one_line": out.get("one_line") or fallback["one_line"], "paragraph": out.get("paragraph", "")}
    except Exception:
        return fallback
