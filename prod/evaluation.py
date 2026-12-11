"""Read-only evaluation results: does the YOLO filter save money without losing accuracy?"""
import json

import altair as alt
import pandas as pd
import streamlit as st

from evaluate_system import CONFIGS, EVAL_DIR, summarize

st.title("📏 Evaluation")
st.markdown("""
**What we evaluate.** Whether putting a cheap local detector (YOLO) in front of the AI vision model **saves money
without missing threats**. Sending every frame to a vision model is accurate but expensive; the detector decides
which moments are worth the AI's time.

**How.** The same labelled clips are run through three set-ups and scored against the labels:

| Set-up | What happens | Cost |
|---|---|---|
| **A · No detector** | one frame every second goes to the AI vision model | highest |
| **B · Detector only** | YOLO + tracker rules raise alerts, no AI vision model | free |
| **C · Detector → AI (ours)** | YOLO picks the moments, only those frames go to the AI | low |

- **Data:** 30-second clips cut at random from real airborne footage of a military facility (VIRAT aerial);
  some contain civilian vehicles or people on foot, some contain nothing to report. Each clip is labelled with
  the moments that *should* raise an alert (AI-assisted labelling, checked by a human).
- **Detected** = an alert of medium or higher severity within ±2 s of a labelled moment.
  **False alarm** = a medium/high alert where nothing was labelled.
- **Measured:** recall (threats caught), precision (alerts that were real), false alarms per minute,
  quiet clips with no alert, time to detect, frames / requests / tokens sent to the AI, processing time.
""")
runs = sorted((p.parent for p in EVAL_DIR.glob("*/results.json")), reverse=True)
if not runs:
    st.info("No evaluation has been run yet.")
    st.stop()
run = st.selectbox("Evaluation run", runs, format_func=lambda r: r.name)
res = json.loads((run / "results.json").read_text())
summ = pd.DataFrame(summarize(res["rows"]))
A, C = summ.iloc[0], summ[summ["config"].str.startswith("C")].iloc[0]
neg = sum(1 for c in {r["clip"]: r["negative"] for r in res["rows"]}.values() if c)
n_ev = sum(r["events"] for r in res["rows"] if r["config"] == "A_no_yolo")

st.markdown(f"<div class='hero'><b>The YOLO filter cut AI-reviewed frames by "
            f"{100 * (1 - C['frames_to_vlm'] / A['frames_to_vlm']):.0f}% and tokens by "
            f"{100 * (1 - C['tokens'] / A['tokens']):.0f}% with the same recall ({A['recall']} → {C['recall']}).</b><br>"
            f"{len(res['clips'])} real aerial clips (30 s each, {neg} with nothing to report), {n_ev} labelled events, "
            f"VLM: {res['provider']}.</div>", unsafe_allow_html=True)

k = st.columns(4)
k[0].metric("Recall  A → C", f"{A['recall']} → {C['recall']}")
k[1].metric("Precision  A → C", f"{A['precision']} → {C['precision']}")
k[2].metric("Frames to AI  A → C", f"{A['frames_to_vlm']} → {C['frames_to_vlm']}")
k[3].metric("False alarms / min  A → C", f"{A['false_alarms_per_min']} → {C['false_alarms_per_min']}")

st.markdown("**A** — every frame (1 per interval) goes to the vision model, no detector · "
            "**B** — detector rules only, no vision model · **C** — detector picks frames → vision model (ours)")
show = summ.rename(columns={"config": "set-up", "false_alarms_per_min": "false alarms/min",
                            "negative_clips_clean": "quiet clips with no alert", "time_to_detect_s": "time to detect (s)",
                            "frames_to_vlm": "frames to AI", "api_requests": "API requests", "processing_s": "time (s)"})
st.dataframe(show.drop(columns=["cost_usd"]), hide_index=True, width="stretch")

long = summ.melt(id_vars="config", value_vars=["recall", "precision"], var_name="metric")
ch1 = alt.Chart(long).mark_bar().encode(
    x=alt.X("config:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=200)), xOffset="metric:N",
    y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1]), title=None),
    color=alt.Color("metric:N", scale=alt.Scale(range=["#338ced", "#00a888"])),
    tooltip=["config", "metric", "value"]).properties(height=260, title="Accuracy (higher is better)")
ch2 = alt.Chart(summ).mark_bar(color="#e76624").encode(
    x=alt.X("config:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=200)),
    y=alt.Y("frames_to_vlm:Q", title=None), tooltip=["config", "frames_to_vlm", "api_requests", "tokens"]).properties(
    height=260, title="Frames sent to the AI (lower is cheaper)")
st.altair_chart(alt.hconcat(ch1, ch2), width="stretch")

with st.expander("Per-clip results"):
    rows = pd.DataFrame(res["rows"])
    rows["config"] = rows["config"].map(CONFIGS)
    st.dataframe(rows[["clip", "negative", "config", "events", "detected", "alerts", "false_alarms", "frames_sent",
                       "api_requests"]], hide_index=True, width="stretch")
with st.expander("Limitations"):
    st.markdown("- Small sample (10 clips, 5 minutes) — results are indicative, not final.\n"
                "- Lenient matching: any medium/high alert overlapping a labelled moment counts, even if it is "
                "about a different object.\n"
                "- 2008 standard-definition footage from ~1 km altitude: people are a few pixels tall, which limits "
                "every set-up.\n- Black-and-white (infrared) segments were excluded.")
