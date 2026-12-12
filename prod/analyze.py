"""Live analysis: the clip plays as the drone's live feed and is analysed while it plays
(detector on every frame → AI review of key moments via a queue → alerts → searchable index)."""
import base64
import json
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import stream
from convert import VIDEO_EXT, to_browser_mp4
from missions import MILITARY_BASE
from prod.common import KIND_NAME, SEV_ICON, SEV_ORDER, fmt_t, summarize_patrol
from ui_utils import LIBRARY

UPLOADS = LIBRARY / "uploads"
SAMPLES = LIBRARY / "VIRAT aerial" / "eval_clips"
STATUS = {"provisional": "⏳ Provisional — detector rule, AI review pending",
          "confirmed": "✅ Confirmed by the AI review", "vlm": "🧠 Raised by the AI review",
          "watch": "👀 Low risk — keep watching", "unverified": "❔ Detector rule, no AI-reviewed frame nearby",
          "rule": "📏 Detector rule (AI saw no extra risk)"}

st.title("🛡️ Drone Security Analyst")
st.caption("Play a patrol clip as the drone's **live feed**. A detector watches every frame as it arrives, an AI "
           "vision model reviews only the moments that matter, and alerts appear while the video plays — first as "
           "provisional, then confirmed or dismissed by the AI. Everything is indexed for the Retrieval Analyst.")

s = st.session_state.get("prod_stream")
running = s is not None and s.thread is not None and s.thread.is_alive()

# ------------------------------------------------------------------ input
with st.container(border=True):
    c1, c2 = st.columns([3, 2])
    with c1:
        up = st.file_uploader("Upload a clip (up to ~2 minutes works best)",
                              type=sorted(e.lstrip(".") for e in VIDEO_EXT), disabled=running)
        samples = sorted(SAMPLES.glob("*.mp4")) if SAMPLES.exists() else []
        sample = st.selectbox("…or use a sample patrol clip", [None] + samples, disabled=running,
                              format_func=lambda p: "—" if p is None else p.stem)
    with c2:
        with st.expander("Mission", expanded=False):
            mission = st.text_area("What should the drone watch for?", MILITARY_BASE, height=170,
                                   label_visibility="collapsed", disabled=running)
        with st.expander("Playback", expanded=False):
            speed = st.select_slider("Speed", [1.0, 2.0, 5.0], value=1.0, format_func=lambda x: f"{x:g}×",
                                     disabled=running)
            delay = st.slider("Display delay (s)", 0, 15, 8, disabled=running,
                              help="The player runs this far behind live processing, so most alerts are already "
                                   "confirmed by the AI when their moment is on screen.")
    b1, b2 = st.columns([4, 1])
    go = b1.button("▶ Start live analysis", type="primary", width="stretch",
                   disabled=running or (up is None and sample is None))
    if b2.button("■ Stop", width="stretch", disabled=not running):
        s.stop()

if go:
    if not os.environ.get("GEMINI_API_KEY"):
        st.error("GEMINI_API_KEY is missing (Streamlit secrets / .env).")
        st.stop()
    if up is not None:
        UPLOADS.mkdir(parents=True, exist_ok=True)
        dst = UPLOADS / up.name
        dst.write_bytes(up.getbuffer())
        with st.spinner("Preparing video…"):
            video = to_browser_mp4(dst)
    else:
        video = sample
    st.session_state["prod_stream"] = stream.Stream(video, speed=speed, mission=mission, embed=True).start()
    st.session_state["prod_delay"] = delay
    st.session_state.pop("prod_summary", None)
    st.rerun()

if s is None:
    st.info("Choose a sample clip (or upload one) and press **Start live analysis**.")
    st.stop()


# ------------------------------------------------------------------ live view
@st.cache_data(show_spinner=False, max_entries=3)
def _b64(path: str, mtime: float) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def player(s, delay):
    S = s.state
    b64 = _b64(str(s.video), s.video.stat().st_mtime)
    components.html(f"""
<div style="position:relative;font-family:sans-serif">
<video id="v" muted playsinline style="width:100%;border-radius:8px;background:#000"
       src="data:video/mp4;base64,{b64}"></video>
<div id="lbl" style="position:absolute;top:8px;left:8px;color:#fff;background:#000a;padding:3px 8px;border-radius:6px;font-size:13px"></div>
</div>
<script>
const v=document.getElementById('v'), lbl=document.getElementById('lbl');
const start={S['feed_start']}, D={delay}, sp={S.get('speed', 1.0)};
v.playbackRate=sp;
function tick(){{
  const p=(Date.now()/1000-start-D)*sp;
  if(p<0){{ v.pause(); v.currentTime=0; lbl.innerText='● buffering — playback starts in '+(-p/sp).toFixed(1)+' s'; }}
  else if(p>=v.duration){{ v.pause(); lbl.innerText='■ end of feed'; }}
  else {{ if(Math.abs(v.currentTime-p)>0.4) v.currentTime=p; if(v.paused) v.play();
          lbl.innerText='● LIVE  (display delay '+D+' s)  ·  '+p.toFixed(1)+' s'; }}
  setTimeout(tick,250);
}}
v.addEventListener('loadedmetadata', tick);
</script>""", height=470)


left, right = st.columns([3, 2])
delay = st.session_state.get("prod_delay", 8)
with left:
    if s.state.get("feed_start"):
        player(s, delay)
    else:
        st.info("Loading models and starting the feed…")


@st.fragment(run_every=1.0)
def live_panel():
    s = st.session_state["prod_stream"]
    S = s.state
    if S.get("feed_start") and st.session_state.get("prod_player_for") != s.run_id:
        st.session_state["prod_player_for"] = s.run_id
        st.rerun(scope="app")                                 # draw the synced player once the feed starts
    done = S["status"] in ("finished", "stopped", "error")
    seen_t = 1e9 if done else ((time.time() - S["feed_start"] - delay) * S.get("speed", 1.0) if S.get("feed_start") else -1)
    with s.lock:
        alerts = sorted([a for a in S["alerts"] if a["t"] <= seen_t], key=lambda a: (SEV_ORDER[a["severity"]], a["t"]))
        n_dismissed = sum(1 for a in S["dismissed"] if a["t"] <= seen_t)
        frame = S["frame"]
    v, e = S["vlm"], S["embed"]
    st.markdown(f"**{'🟢 LIVE' if S['status'] == 'live' else S['status'].capitalize()}** · feed "
                f"{fmt_t(S['t'])} / {fmt_t(S['duration'])}")
    m = st.columns(3)
    m[0].metric("Alerts", len(alerts))
    m[1].metric("Moments → AI", f"{v.get('done', 0)}/{v.get('queued', 0)}")
    m[2].metric("Indexed", e.get("vectors", 0))
    if any("429" in x or "RESOURCE_EXHAUSTED" in x for x in S["errors"]) or v.get("failed"):
        st.warning("⚠️ Some moments could not be reviewed by the AI (free-tier quota?). Detector alerts still apply.")
    if not alerts:
        st.caption("No alerts yet." if not done else "")
    for a in alerts:
        with st.expander(f"{SEV_ICON[a['severity']]} **{a['severity'].upper()}** · {fmt_t(a['t'])} · "
                         f"{KIND_NAME.get(a['kind'], a['kind'])}", expanded=a["severity"] == "high"):
            st.caption(STATUS.get(a["status"], a["status"]))
            st.markdown(a["detail"][:400])
            if a.get("action"):
                st.markdown(f"**Action:** {a['action']}")
            r = S["results"].get(a.get("frame_id")) if a.get("frame_id") is not None else None
            if r:
                st.image(r["path"], width="stretch")
    if n_dismissed:
        st.caption(f"❌ {n_dismissed} detector hit(s) dismissed by the AI review")
    if frame is not None and not done:
        st.image(frame, caption="detector view (latest processed frame)", width=240)
    if done and st.session_state.get("prod_done") != s.run_id:
        st.session_state["prod_done"] = s.run_id
        st.rerun(scope="app")                                 # show the summary section once


with right:
    live_panel()

# ------------------------------------------------------------------ after the feed
S = s.state
if S["status"] in ("finished", "stopped"):
    if st.session_state.get("prod_summary", {}).get("run") != s.run_id:
        with st.spinner("Writing the patrol summary…"):
            summ = summarize_patrol({"alerts": {"alerts": S["alerts"]}, "desc": S["results"]}, s.mission)
        (s.dir / "summary.json").write_text(json.dumps(summ, indent=1))
        st.session_state["prod_summary"] = {"run": s.run_id, **summ}
    summ = st.session_state["prod_summary"]
    st.markdown(f"<div class='hero'><b>{summ.get('one_line', '')}</b><br>{summ.get('paragraph', '')}</div>",
                unsafe_allow_html=True)
    st.page_link("prod/retrieval_analyst.py", label="Ask questions about this footage → Retrieval Analyst", icon="🔎")
    with st.expander(f"Moments reviewed by the AI ({len(S['selected'])})"):
        items = sorted(S["selected"], key=lambda k: k["timestamp_s"])
        for row in range(0, len(items), 4):
            cols = st.columns(4)
            for c, kf in zip(cols, items[row:row + 4]):
                d = (S["results"].get(kf["frame_id"]) or {}).get("description") or {}
                c.image(kf["path"], width="stretch")
                c.caption(f"{SEV_ICON.get(d.get('risk_hint', 'none'), '⚪')} {fmt_t(kf['timestamp_s'])} — "
                          f"{d.get('scene', '')[:90]}")
    with st.expander("Processing log (queues & transactions)"):
        st.caption(f"AI calls: {S['vlm'].get('batches', 0)} · vectors indexed: {S['embed'].get('vectors', 0)} · "
                   f"namespace `{S['namespace']}`")
        st.dataframe(pd.DataFrame(list(S["log"])), hide_index=True, width="stretch", height=260)
elif S["status"] == "error":
    for err in S["errors"]:
        st.error(err)
