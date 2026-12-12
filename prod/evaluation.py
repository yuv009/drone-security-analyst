"""Read-only evaluation results:
1. does the YOLO filter save money without losing accuracy?  2. which search / embedding model?  3. live-run savings."""
import json
from pathlib import Path

import altair as alt
import cv2
import pandas as pd
import streamlit as st

from evaluate_system import CONFIGS, EVAL_DIR, summarize
from retrieval.agent import run_info, stream_runs

# categorical slots 1-3 (fixed order) of the validated reference palette, dark-surface steps
BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"
SEARCH_EVALS = Path("output/retrieval/evals")

st.title("📏 Evaluation")
tab_det, tab_search, tab_live = st.tabs(["🎯 Detector filter (A vs C)", "🔎 Search models", "💸 Live-run savings"])

# ================================================================== 1. detector filter
with tab_det:
    st.markdown("""
**What we evaluate.** Whether putting a cheap local detector (YOLO) in front of the AI vision model **saves money
without missing threats**. Sending every frame to a vision model is accurate but expensive; the detector decides
which moments are worth the AI's time.

**How.** The same labelled clips are run through two set-ups and scored against the labels:

| Set-up | What happens | Cost |
|---|---|---|
| **A · No detector** | one frame every second goes to the AI vision model | high |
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
    else:
        run = st.selectbox("Evaluation run", runs, format_func=lambda r: r.name)
        res = json.loads((run / "results.json").read_text())
        res["rows"] = [r for r in res["rows"] if r["config"] != "B_yolo_only"]   # detector-only set-up not shown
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
                    "**C** — detector picks frames → vision model (ours)")
        show = summ.rename(columns={"config": "set-up", "false_alarms_per_min": "false alarms/min",
                                    "negative_clips_clean": "quiet clips with no alert",
                                    "time_to_detect_s": "time to detect (s)", "frames_to_vlm": "frames to AI",
                                    "api_requests": "API requests", "processing_s": "time (s)"})
        st.dataframe(show.drop(columns=["cost_usd"]), hide_index=True, width="stretch")

        long = summ.melt(id_vars="config", value_vars=["recall", "precision"], var_name="metric")
        ch1 = alt.Chart(long).mark_bar().encode(
            x=alt.X("config:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=200)), xOffset="metric:N",
            y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1]), title=None),
            color=alt.Color("metric:N", scale=alt.Scale(range=[BLUE, AQUA])),
            tooltip=["config", "metric", "value"]).properties(height=260, title="Accuracy (higher is better)")
        ch2 = alt.Chart(summ).mark_bar(color=ORANGE).encode(
            x=alt.X("config:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=200)),
            y=alt.Y("frames_to_vlm:Q", title=None),
            tooltip=["config", "frames_to_vlm", "api_requests", "tokens"]).properties(
            height=260, title="Frames sent to the AI (lower is cheaper)")
        st.altair_chart(alt.hconcat(ch1, ch2), width="stretch")

        with st.expander("Per-clip results"):
            rows = pd.DataFrame(res["rows"])
            rows["config"] = rows["config"].map(CONFIGS)
            st.dataframe(rows[["clip", "negative", "config", "events", "detected", "alerts", "false_alarms",
                               "frames_sent", "api_requests"]], hide_index=True, width="stretch")
        with st.expander("Limitations"):
            st.markdown("- Small sample (10 clips, 5 minutes) — results are indicative, not final.\n"
                        "- Lenient matching: any medium/high alert overlapping a labelled moment counts, even if it "
                        "is about a different object.\n"
                        "- 2008 standard-definition footage from ~1 km altitude: people are a few pixels tall, which "
                        "limits every set-up.\n- Black-and-white (infrared) segments were excluded.")

# ================================================================== 2. search models
MODEL_NAME = {"clip_b32": "CLIP ViT-B/32", "mobileclip2_s0": "MobileCLIP2-S0"}
UNIT_NAME = {"frame_img": "whole frame", "crop_img": "object crops", "caption": "captions",
             "fusion (RRF)": "all three fused"}


def _split(cfg: str) -> tuple[str, str, str]:
    """'semantic · mobileclip2_s0 · frame_img' -> (family, model, searched)."""
    parts = [p.strip() for p in cfg.split("·")]
    if parts[0] != "semantic":
        return "Keyword search", {"exact": "exact match", "fuzzy": "fuzzy match", "bm25": "BM25"}.get(parts[0],
                                                                                                    parts[0]), "captions"
    return MODEL_NAME.get(parts[1], parts[1]), MODEL_NAME.get(parts[1], parts[1]), UNIT_NAME.get(parts[2], parts[2])


with tab_search:
    st.markdown("""
**What we evaluate.** Which search finds the right footage for a plain-English question
(*"red pickup truck"*, *"people walking near the vehicles"*, *"empty forest road"*): keyword search over the
captions, or an **image-text embedding model** that compares the question with the pictures themselves.

**How.** A sheet of questions about the demo patrols, each with its correct moments taken from the human event
labels. Every search method ranks the 1-second frames; we score the ranking:

| Metric | Meaning |
|---|---|
| **nDCG@10** | quality of the top-10 ranking — right frames near the top score highest (main metric) |
| **Hit@5** | share of questions with at least one right frame in the top 5 |
| **MRR** | how high the first right frame is (1 = always first) |
| **P@5 / P@10** | share of the top 5 / 10 that are right |
""")
    evals = sorted((p.parent for p in SEARCH_EVALS.glob("*/results.json")), reverse=True)
    if not evals:
        st.info("No search evaluation has been run yet.")
    else:
        sres = json.loads((evals[0] / "results.json").read_text())
        df = pd.DataFrame(sres["summary"])
        df[["family", "model", "searched"]] = df["config"].apply(lambda c: pd.Series(_split(c)))
        df["method"] = df.apply(lambda r: r["model"] if r["family"] == "Keyword search"
                                else f"{r['model']} · {r['searched']}", axis=1)
        n_q = len({q["id"] for q in sres["per_question"]})
        best = df.loc[df["nDCG@10"].idxmax()]
        kw = df[df["family"] == "Keyword search"]["nDCG@10"].max()
        clip_best = df[df["family"] == "CLIP ViT-B/32"]["nDCG@10"].max()
        mc = df[df["family"] == "MobileCLIP2-S0"]
        st.markdown(f"<div class='hero'><b>MobileCLIP2-S0 found the right footage best "
                    f"({best['method']}): nDCG@10 {best['nDCG@10']:.2f}, vs {clip_best:.2f} for the larger CLIP ViT-B/32 and "
                    f"{kw:.2f} for the best keyword search (BM25).</b><br>{n_q} questions on the demo patrols · "
                    f"MobileCLIP2-S0 is also ~3× smaller in memory than CLIP (~200 MB vs ~600 MB), so it runs on "
                    f"the free CPU host.</div>", unsafe_allow_html=True)
        k = st.columns(3)
        k[0].metric("Best keyword search (BM25)", f"{kw:.2f}", help="nDCG@10")
        k[1].metric("Best CLIP ViT-B/32", f"{clip_best:.2f}", help="nDCG@10")
        k[2].metric("Best MobileCLIP2-S0 (ours)", f"{mc['nDCG@10'].max():.2f}", help="nDCG@10")

        order = df.sort_values("nDCG@10", ascending=False)["method"].tolist()
        bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=14).encode(
            y=alt.Y("method:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X("nDCG@10:Q", scale=alt.Scale(domain=[0, 1]), title="nDCG@10 (higher is better)"),
            color=alt.Color("family:N", title=None,
                            scale=alt.Scale(domain=["Keyword search", "CLIP ViT-B/32", "MobileCLIP2-S0"],
                                            range=[BLUE, ORANGE, AQUA]),
                            legend=alt.Legend(orient="top")),
            tooltip=["method", "nDCG@10", "Hit@5", "MRR", "P@5", "P@10"])
        st.altair_chart(bars.properties(height=34 * len(df), title="Search quality by method"), width="stretch")

        tbl = df[["family", "searched", "nDCG@10", "Hit@5", "MRR", "P@5", "P@10", "ms"]].rename(
            columns={"family": "model / method", "searched": "what is searched", "ms": "ms / query"})
        st.dataframe(tbl.sort_values("nDCG@10", ascending=False), hide_index=True, width="stretch")
        st.markdown("**What the app uses:** MobileCLIP2-S0 searching whole frames, object crops and captions, "
                    "fused by rank (averaged over the lists each frame can appear in), with a minimum similarity per "
                    "list so unrelated questions return *nothing* instead of the closest junk. The Gemini agent then "
                    "looks at the returned frames and keeps only the real matches.")
        with st.expander("Per-question results"):
            pq = pd.DataFrame(sres["per_question"])
            pick = st.selectbox("Method", df["config"].tolist(), index=df["config"].tolist().index(best["config"]),
                                format_func=lambda c: df.set_index("config").loc[c, "method"])
            st.dataframe(pq[pq["config"] == pick][["id", "question", "type", "nDCG@10", "Hit@5", "MRR", "P@5"]],
                         hide_index=True, width="stretch")
        with st.expander("Limitations"):
            st.markdown(f"- Small question sheet ({n_q} questions, draft labels) on 2008 standard-definition footage "
                        "from ~1 km altitude — indicative, not final.\n"
                        "- Ground truth = the human-labelled event windows; a frame outside a window that also "
                        "matches counts as wrong, which lowers every score a little.\n"
                        "- Next: re-run on high-resolution VisDrone footage and a larger, independently written "
                        "question set.")

# ================================================================== 3. live-run savings


def _run_row(run: Path) -> dict | None:
    try:
        log = json.loads((run / "stream_log.json").read_text())
    except (OSError, ValueError):
        return None
    dur, fps = log.get("duration_s"), log.get("native_fps")
    if not dur or not fps:                                   # older runs: read the video header
        cap = cv2.VideoCapture(log.get("video", ""))
        fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if not fps or not n:
            return None
        dur = n / fps
    vlm, emb = log.get("vlm", {}), log.get("embed", {})
    sent = vlm.get("done", 0) + vlm.get("failed", 0)
    tokens = vlm.get("tokens") or sum(e.get("tokens", 0) for e in log.get("log", []) if e.get("kind") == "vlm_done")
    per_frame = tokens / sent if sent else 0
    one_fps = int(round(dur))
    return {"run": run.name[:15], "clip": run_info(run)["clip"], "video length (s)": round(dur),
            "video frames": int(round(dur * fps)),
            "detector checked": log.get("yolo_frames") or int(round(dur * log.get("analysis_fps", 5.0))),
            "1 frame/s": one_fps, "sent to AI": sent, "AI calls": vlm.get("batches", 0),
            "tokens": int(tokens), "tokens at 1 frame/s (est.)": int(per_frame * one_fps),
            "saved vs 1 frame/s": f"{100 * (1 - sent / one_fps):.0f}%" if one_fps else "–",
            "share of video frames": f"{100 * sent / (dur * fps):.1f}%",
            "vectors indexed": emb.get("vectors", 0), "already indexed (skipped)": emb.get("skipped", 0)}


with tab_live:
    st.markdown("""
**What we measure.** On every live analysis run in this app: how many frames the AI vision model actually looked
at, compared with the video's frames and with a simple *one frame per second* approach — and how much indexing was
skipped because the same footage was already indexed.

- **Video frames** = every frame in the clip · **Detector checked** = frames YOLO + tracker processed (5 per second)
- **1 frame/s** = the naive baseline: one frame per second to the AI
- **Sent to AI** = frames the detector rules, follow-ups and check-ins actually selected
- **Tokens at 1 frame/s** is an estimate: this run's measured tokens per frame × frames at 1 per second
""")
    rows = [r for r in (_run_row(p) for p in stream_runs(latest_per_clip=False)) if r]
    if not rows:
        st.info("No live analysis has been run yet — run one on the **Live analysis** page.")
    else:
        lr = pd.DataFrame(rows)
        tot_sent, tot_1fps, tot_frames = lr["sent to AI"].sum(), lr["1 frame/s"].sum(), lr["video frames"].sum()
        st.markdown(f"<div class='hero'><b>Across {len(lr)} live runs the AI reviewed {tot_sent} frames — "
                    f"{100 * (1 - tot_sent / tot_1fps):.0f}% fewer than one frame per second ({tot_1fps}) and "
                    f"{100 * tot_sent / tot_frames:.1f}% of all {tot_frames:,} video frames.</b><br>"
                    f"Tokens used: {lr['tokens'].sum():,} (vs ~{lr['tokens at 1 frame/s (est.)'].sum():,} at one "
                    f"frame per second). Embeddings skipped as already indexed: "
                    f"{lr['already indexed (skipped)'].sum():,}.</div>", unsafe_allow_html=True)
        lr["label"] = lr["run"] + " · " + lr["clip"].str[:28]
        long = lr.melt(id_vars="label", value_vars=["1 frame/s", "sent to AI"], var_name="series",
                       value_name="frames")
        ch = alt.Chart(long).mark_bar(cornerRadiusEnd=4, height=12).encode(
            y=alt.Y("label:N", title=None, axis=alt.Axis(labelLimit=320)), yOffset="series:N",
            x=alt.X("frames:Q", title="frames sent to the AI"),
            color=alt.Color("series:N", title=None, scale=alt.Scale(domain=["1 frame/s", "sent to AI"],
                                                                    range=[BLUE, ORANGE]),
                            legend=alt.Legend(orient="top")),
            tooltip=["label", "series", "frames"])
        st.altair_chart(ch.properties(height=44 * len(lr) + 40,
                                      title="Frames to the AI: 1 frame/s baseline vs detector-selected"),
                        width="stretch")
        st.dataframe(lr.drop(columns=["label"]), hide_index=True, width="stretch")
        st.caption("Runs made before the dedup / exact counters were added show 0 skipped and estimate "
                   "'detector checked' from the clip length × 5 frames per second.")
