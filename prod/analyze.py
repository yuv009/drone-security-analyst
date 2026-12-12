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

import commander
import stream
from convert import VIDEO_EXT, to_browser_mp4
from missions import MILITARY_BASE
from prod.common import KIND_NAME, SEV_ICON, SEV_ORDER, fmt_t, summarize_patrol
from retrieval import agent as A
from tracking import COLORS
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
        with st.expander("Playback", expanded=False):
            speed = st.select_slider("Speed", [1.0, 2.0, 5.0], value=1.0, format_func=lambda x: f"{x:g}×",
                                     disabled=running)
            delay = st.slider("Display delay (s)", 0, 15, 8, disabled=running,
                              help="The player runs this far behind live processing, so most alerts are already "
                                   "confirmed by the AI when their moment is on screen.")
    # ---- mission -> Commander -> detector rules + AI-review prompt (configured once, before the feed)
    with st.expander("🧭 Mission — the Commander sets up the detector rules and the AI review from it", expanded=True):
        mission = st.text_area("What should the drone watch for? (plain English)", MILITARY_BASE, height=110,
                               disabled=running)
        if st.button("🧭 Configure", disabled=running or not mission.strip(),
                     help="One AI call turns the mission into detector rules + an AI-review prompt. You can edit "
                          "them before starting. If you skip this, Start configures automatically."):
            try:
                with st.spinner("The Commander is configuring the patrol…"):
                    prof, fixes = commander.configure(mission)
                st.session_state.update(prod_profile=prof, prod_fixes=fixes,
                                        prod_pver=st.session_state.get("prod_pver", 0) + 1)
            except Exception as ex:                                                  # noqa: BLE001
                st.error(f"Commander failed: {ex}")
        prof = st.session_state.get("prod_profile")
        if prof and prof["mission"] != mission.strip():
            st.caption("⚠️ The mission text changed — press **Configure** again (or Start will re-configure).")
            prof = None
        edited = None
        if prof:
            pv = st.session_state.get("prod_pver", 0)
            st.success(f"**{prof['summary']}**")
            if prof.get("reasoning"):
                st.caption("Why: " + prof["reasoning"])
            for f in st.session_state.get("prod_fixes", []):
                st.caption("🔧 Safety check adjusted: " + f)
            rc = st.columns(4)
            names = {"new_person": "New person appears", "loitering": "Loitering in zone",
                     "crowd": "Crowd / group", "civilian_vehicle": "Vehicle colour"}
            rules = {k: rc[i].toggle(names[k], prof["rules"][k], key=f"pr_{k}_{pv}", help=commander.RULES[k],
                                     disabled=running) for i, k in enumerate(commander.RULES)}
            nc = st.columns(4)
            lo, hi = commander.RANGES["loiter_s"]
            loiter = nc[0].number_input("Loiter limit (s)", lo, hi, float(prof["loiter_s"]), key=f"plo_{pv}",
                                        disabled=running or not rules["loitering"])
            lo, hi = commander.RANGES["crowd_n"]
            crowd = nc[1].number_input("Group size (people)", lo, hi, int(prof["crowd_n"]), key=f"pcr_{pv}",
                                       disabled=running or not rules["crowd"])
            lo, hi = commander.RANGES["heartbeat_s"]
            hb = nc[2].number_input("AI check-in every (s)", lo, hi, float(prof["heartbeat_s"]), key=f"phb_{pv}",
                                    disabled=running, help="The AI also reviews one frame this often, even if no "
                                                           "detector rule fired (catches what the detector can't see).")
            zones = list(commander.ZONES)
            zone = nc[3].selectbox("Zone of interest", zones, zones.index(prof["zone"]), key=f"pzn_{pv}",
                                   disabled=running)
            colors = st.multiselect("Vehicle colours that raise an alert", COLORS, prof["bad_colors"],
                                    key=f"pbc_{pv}", disabled=running or not rules["civilian_vehicle"])
            vlm_p = st.text_area("Instructions for the AI review", prof["vlm_prompt"], height=110,
                                 key=f"pvp_{pv}", disabled=running)
            nd = st.text_input("The detector can't see these — only the AI review can (comma-separated)",
                               ", ".join(prof["not_detectable"]), key=f"pnd_{pv}", disabled=running)
            edited, _ = commander.validate(
                {**prof, "rules": rules, "loiter_s": loiter, "crowd_n": crowd, "heartbeat_s": hb, "zone": zone,
                 "bad_colors": colors, "vlm_prompt": vlm_p,
                 "not_detectable": [x.strip() for x in nd.split(",") if x.strip()]}, mission)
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
    if edited is None:                                   # not configured yet -> configure now, as is
        try:
            with st.spinner("The Commander is configuring the patrol…"):
                edited, fixes = commander.configure(mission)
            st.session_state.update(prod_profile=edited, prod_fixes=fixes,
                                    prod_pver=st.session_state.get("prod_pver", 0) + 1)
        except Exception as ex:                                                      # noqa: BLE001
            st.error(f"Commander failed ({ex}) — using the default military rules.")
            edited = None
    if edited:
        s_new = stream.Stream(video, speed=speed, embed=True, dedup=True, params=commander.to_params(edited),
                              heartbeat_s=edited["heartbeat_s"], mission=commander.vlm_mission(edited))
    else:
        s_new = stream.Stream(video, speed=speed, mission=mission, embed=True, dedup=True)
    s_new.dir.mkdir(parents=True, exist_ok=True)
    (s_new.dir / "profile.json").write_text(json.dumps(edited or {"mission": mission, "default": True}, indent=1))
    st.session_state["prod_stream"] = s_new.start()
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
    m[2].metric("Indexed", e.get("vectors", 0),
                delta=f"{e['skipped']} already indexed" if e.get("skipped") else None, delta_color="off",
                help="Seconds of this clip that were already indexed in an earlier run are not embedded again.")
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

# ------------------------------------------------------------------ ask about this feed (works while it plays)
st.divider()
st.subheader("💬 Ask about this feed")
st.caption("Questions are answered from this feed only — what has been analysed so far (refreshed every ~10 s while "
           "it plays). For all patrols, use the Retrieval Analyst.")
if not os.environ.get("PINECONE_API_KEY"):
    st.warning("PINECONE_API_KEY is needed for questions (Streamlit secrets / .env).")
    st.stop()


def feed_agent(s):
    """Agent over this run only; data reloaded on every question so a running feed is up to date."""
    if not (s.dir / "items.jsonl").exists():
        return None
    tools = A.Tools(A.DemoData(runs=[s.dir], demo=False), stream._embedder())
    conv = st.session_state.get("feed_conv")
    if conv is None or getattr(conv, "run_id", None) != s.run_id:
        conv = A.Agent(tools, mission=s.mission)
        conv.run_id = s.run_id
        st.session_state["feed_conv"], st.session_state["feed_hist"] = conv, []
    else:
        conv.set_tools(tools)
    return conv


hist = st.session_state.get("feed_hist", []) if getattr(st.session_state.get("feed_conv"), "run_id", None) == s.run_id else []
examples = ["How many people have been seen so far?", "Show me groups of people",
            "Any high alerts? What should I do?"]
q = None
ec = st.columns(len(examples) + 1)
for c, ex in zip(ec, examples):
    if c.button(ex, width="stretch", key=f"fq_{ex}"):
        q = ex
if ec[-1].button("New conversation", width="stretch") and st.session_state.get("feed_conv"):
    st.session_state["feed_conv"].reset()
    hist = st.session_state["feed_hist"] = []
q = st.chat_input("Ask about this feed…") or q
if q:
    with st.spinner("Searching this feed…"):
        conv = feed_agent(s)
        if conv is None:
            r = {"answer": "Nothing has been indexed yet — give the feed a few seconds.", "trace": [],
                 "evidence": {}, "seconds": 0}
        else:
            try:
                r = conv.ask(q)
            except Exception as e:                                                   # noqa: BLE001
                r = {"answer": f"Sorry — {type(e).__name__}: {e}", "trace": [], "evidence": {}, "seconds": 0}
            hist = st.session_state["feed_hist"]
    hist.append((q, r))
    st.session_state["feed_hist"] = hist
for q_, r in reversed(hist):
    with st.chat_message("user"):
        st.write(q_)
    with st.chat_message("assistant"):
        st.markdown(r["answer"])
        refs = [x for x in A.cited_refs(r["answer"]) if x in r["evidence"]]
        if refs:
            cols = st.columns(4)
            for n, ref in enumerate(refs[:8]):
                ev = r["evidence"][ref]
                cols[n % 4].image(ev["path"], caption=f"[{ref}] {ev['label']}")
        if r.get("trace"):
            with st.expander(f"How this was answered · {r['seconds']} s"):
                for t in r["trace"]:
                    st.markdown(f"**{t['tool']}** `{json.dumps(t['args'])}`")
                    st.json(t["result"], expanded=False)
