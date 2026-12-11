"""Upload drone footage → YOLO → VLM → alerts. Alerts summarised, each expandable to its frames."""
import json
import os
import time

import streamlit as st

from convert import VIDEO_EXT, to_browser_mp4
from missions import MILITARY_BASE
from pipeline import run_pipeline
from prod.common import (KIND_NAME, PROD_RUNS, SEV_ICON, SEV_ORDER, boxed, fmt_t, load_run,
                         summarize_patrol)
from ui_utils import LIBRARY

UPLOADS = LIBRARY / "uploads"
SAMPLES = LIBRARY / "VIRAT aerial" / "eval_clips"

st.title("🛡️ Drone Security Analyst")
st.caption("Upload footage from a patrol drone. A local detector watches every frame, an AI vision model reviews "
           "only the moments that matter, and you get prioritised alerts with the evidence frames.")

# ------------------------------------------------------------------ input
past = sorted(PROD_RUNS.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True) if PROD_RUNS.exists() else []
with st.container(border=True):
    c1, c2 = st.columns([3, 2])
    with c1:
        up = st.file_uploader("Upload a clip (up to ~2 minutes works best)",
                              type=sorted(e.lstrip(".") for e in VIDEO_EXT))
        samples = sorted(SAMPLES.glob("*.mp4")) if SAMPLES.exists() else []
        sample = st.selectbox("…or use a sample patrol clip", [None] + samples,
                              format_func=lambda p: "—" if p is None else p.stem)
    with c2:
        with st.expander("Mission", expanded=False):
            mission = st.text_area("What should the drone watch for?", MILITARY_BASE, height=170,
                                   label_visibility="collapsed")
        with st.expander("Advanced", expanded=False):
            provider = st.radio("Vision model", ["gemini", "groq"], horizontal=True)
            kv = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}[provider]
            if not os.environ.get(kv):
                k = st.text_input(kv, type="password")
                if k:
                    os.environ[kv] = k
    go = st.button("Analyze footage", type="primary", width="stretch", disabled=up is None and sample is None)

if go:
    if not os.environ.get(kv):
        st.error(f"Add {kv} in Advanced (or in .streamlit/secrets.toml).")
        st.stop()
    if up is not None:
        UPLOADS.mkdir(parents=True, exist_ok=True)
        dst = UPLOADS / up.name
        dst.write_bytes(up.getbuffer())
        with st.spinner("Preparing video…"):
            video = to_browser_mp4(dst)
    else:
        video = sample
    run_dir = PROD_RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}_{video.stem}"
    with st.status("Analyzing footage…", expanded=True) as status:
        p1 = st.progress(0.0, text="① Detecting and tracking people & vehicles")
        info = st.empty()

        def on_track_progress(f, _=None):
            p1.progress(min(1.0, float(f)), text=f"① Detecting and tracking people & vehicles — {100 * float(f):.0f}%")

        def on_tracked(res, sel):
            info.markdown(f"① Found **{res['stats']['person_tracks']} people** and **{res['stats']['vehicle_tracks']} "
                          f"vehicles** · **{sel['stats']['vlm_frames']}** moments worth a closer look "
                          f"(of {sel['stats']['baseline_frames']})")

        p2 = st.progress(0.0, text="② AI review of key moments")

        def on_result(r, done, total):
            p2.progress(done / total, text=f"② AI review of key moments — {done}/{total}")

        try:
            run_pipeline(video, run_dir, provider, 0.5, 0.0, 5, 0, on_result=on_result, batch_size=5,
                         source="prod", filter="tracker",
                         triggers=("new_person", "loitering", "crowd", "civilian_vehicle"), heartbeat_s=30.0,
                         on_tracked=on_tracked, on_track_progress=on_track_progress, mission=mission)
            errs = [json.loads(l).get("error") for l in (run_dir / "descriptions.jsonl").read_text().splitlines()
                    if l.strip() and json.loads(l).get("error")]
            quota = [e for e in errs if "429" in e or "RESOURCE_EXHAUSTED" in e or "quota" in e.lower()]
            if quota:
                st.warning(f"⚠️ The vision model's free-tier quota ran out — {len(errs)} frame(s) were not reviewed by "
                           "the AI. Alerts below come from the detector only for those moments. Try again later.")
            elif errs:
                st.warning(f"⚠️ {len(errs)} frame(s) could not be reviewed by the AI: {errs[0][:200]}")
            st.write("③ Raising alerts and writing the summary…")
            run = load_run(run_dir)
            summ = summarize_patrol(run, mission)
            (run_dir / "summary.json").write_text(json.dumps(summ, indent=1))
            status.update(label="Analysis complete", state="complete", expanded=False)
            st.session_state["prod_run"] = str(run_dir)
        except Exception as e:
            status.update(label="Analysis failed", state="error")
            st.error(f"{type(e).__name__}: {e}")
            st.stop()
    past = sorted(PROD_RUNS.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)

# ------------------------------------------------------------------ results
if not past:
    st.stop()
runs = [p.parent for p in past]
cur = st.session_state.get("prod_run")
idx = next((i for i, r in enumerate(runs) if str(r) == cur), 0)
run_path = st.selectbox("Analysis", runs, index=idx, format_func=lambda r: r.name.split("_", 1)[1] + "  ·  " +
                        r.name[:13].replace("-", " "))
run = load_run(run_path)
meta, trk, alerts = run["meta"], run["tracking"], run["alerts"]["alerts"]
alerts = sorted(alerts, key=lambda a: (SEV_ORDER[a["severity"]], a["t"]))
summ = run["summary"]

st.markdown(f"<div class='hero'><b>{summ.get('one_line', '')}</b><br>{summ.get('paragraph', '')}</div>",
            unsafe_allow_html=True)

ts = trk.get("stats", {})
sel = trk.get("selection", {}).get("stats", {})
k = st.columns(5)
k[0].metric("High alerts", sum(a["severity"] == "high" for a in alerts))
k[1].metric("Medium alerts", sum(a["severity"] == "medium" for a in alerts))
k[2].metric("People · vehicles tracked", f"{ts.get('person_tracks', 0)} · {ts.get('vehicle_tracks', 0)}")
k[3].metric("Footage", fmt_t(ts.get("duration_s", 0)))
k[4].metric("Frames reviewed by AI", f"{meta.get('frames_sent', 0)}",
            f"{sel.get('saving_pct', 0):.0f}% fewer than every-2s", delta_color="off")

left, right = st.columns([3, 2])
with right:
    st.video(str(meta.get("video", "")))
with left:
    st.subheader(f"Alerts ({len(alerts)})")
    if not alerts:
        st.success("No alerts — nothing in this footage needs attention.")
    kfs, desc, size = run["kfs"], run["desc"], trk.get("size", [1, 1])
    for a in alerts:
        title = (f"{SEV_ICON[a['severity']]} **{a['severity'].upper()}** · {fmt_t(a['t'])} · "
                 f"{KIND_NAME.get(a['kind'], a['kind'])}" + (f" · ×{a['count']}" if a.get("count", 1) > 1 else ""))
        with st.expander(title, expanded=a is alerts[0] and a["severity"] == "high"):
            st.markdown(f"**What:** {a['detail']}")
            st.markdown(f"**Recommended action:** {a.get('action', '—')}")
            st.caption({"confirmed": "Detector rule confirmed by the AI review.",
                        "vlm": "Raised by the AI review of the frame.",
                        "rule": "Raised by the detector rule (AI saw no extra risk).",
                        "unverified": "Detector rule; no AI-reviewed frame nearby.",
                        "watch": "Low risk — keep watching."}.get(a["status"], a["status"]))
            t0, t1 = a["t"] - 1.5, a.get("last_t", a["t"]) + 1.5
            ids = sorted({i for i, kf in kfs.items() if t0 <= kf["timestamp_s"] <= t1} |
                         ({a["frame_id"]} if a.get("frame_id") is not None else set()))[:6]
            for row in range(0, len(ids), 2):
                cols = st.columns(2)
                for c, i in zip(cols, ids[row:row + 2]):
                    kf, d = kfs.get(i), (desc.get(i) or {}).get("description") or {}
                    if not kf:
                        continue
                    img = boxed(kf["path"], kf.get("dets"), size)
                    if img is not None:
                        c.image(img, width="stretch")
                    c.caption(f"**{fmt_t(kf['timestamp_s'])}** · risk {d.get('risk_hint', '—')} — "
                              f"{d.get('security_notes') or d.get('scene', '')}")

with st.expander(f"All frames reviewed by the AI ({len(run['kfs'])})"):
    items = sorted(run["kfs"].values(), key=lambda k: k["timestamp_s"])
    for row in range(0, len(items), 4):
        cols = st.columns(4)
        for c, kf in zip(cols, items[row:row + 4]):
            d = (run["desc"].get(kf["frame_id"]) or {}).get("description") or {}
            c.image(kf["path"], width="stretch")
            c.caption(f"{SEV_ICON.get(d.get('risk_hint', 'none'), '⚪')} {fmt_t(kf['timestamp_s'])} — {d.get('scene', '')[:90]}")
