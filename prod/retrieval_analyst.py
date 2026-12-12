"""Retrieval Analyst — chat with everything the drone has seen (demo patrols + your live analyses)."""
import json
import os
from pathlib import Path

import streamlit as st

import stream
from retrieval import agent as A

st.title("🔎 Retrieval Analyst")
st.markdown("<div class='hero'>Ask about everything the drone has seen — <i>“how many red vehicles yesterday?”, "
            "“show me people walking near the vehicles”, “any high alerts two days ago, what should I do?”</i> — "
            "answers come with the evidence frames.</div>", unsafe_allow_html=True)

if not os.environ.get("GEMINI_API_KEY") or not os.environ.get("PINECONE_API_KEY"):
    st.error("GEMINI_API_KEY and PINECONE_API_KEY are needed (Streamlit secrets / .env).")
    st.stop()


@st.cache_resource(show_spinner=False)
def get_tools(runs: tuple):
    return A.Tools(A.DemoData(runs=[Path(r) for r in runs]), stream._embedder())   # one shared MobileCLIP2


runs = tuple(str(r) for r in A.stream_runs())
with st.spinner("Loading the footage index…"):
    tools = get_tools(runs)

conv = st.session_state.get("ra_conv")
if conv is None or conv.tools is not tools:                 # new data loaded -> new conversation
    conv = st.session_state["ra_conv"] = A.Agent(tools)
    st.session_state["ra_hist"] = []
hist = st.session_state.setdefault("ra_hist", [])

top = st.columns([3, 1])
top[0].caption(tools.d.describe_time())
if top[1].button("New conversation", width="stretch"):
    conv.reset()
    hist.clear()

examples = ["How many red vehicles were seen yesterday?", "Show me the red pickup truck",
            "Any high alerts two days ago? What should I do?", "Was there a boat anywhere?"]
q = None
cols = st.columns(len(examples))
for c, ex in zip(cols, examples):
    if c.button(ex, width="stretch"):
        q = ex
q = st.chat_input("Ask about the footage…") or q
if q:
    with st.spinner("Searching the footage…"):
        try:
            r = conv.ask(q)
        except Exception as e:
            r = {"answer": f"Sorry — {type(e).__name__}: {e}", "trace": [], "evidence": {}, "seconds": 0, "usage": {}}
    hist.append((q, r))

for q, r in reversed(hist):
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.markdown(r["answer"])
        refs = [x for x in A.cited_refs(r["answer"]) if x in r["evidence"]]
        if refs:
            cols = st.columns(4)
            for n, ref in enumerate(refs[:8]):
                ev = r["evidence"][ref]
                cols[n % 4].image(ev["path"], caption=f"[{ref}] {ev['label']}")
        with st.expander(f"How this was answered · {r['seconds']} s"):
            for t in r["trace"]:
                st.markdown(f"**{t['tool']}** `{json.dumps(t['args'])}`")
                st.json(t["result"], expanded=False)

with st.expander("How it works"):
    st.markdown("""
```
live analysis ─► 1 frame/s + object crops (detector) ─┐
              └► AI captions of key moments ───────────┴─► MobileCLIP2 embeddings ─► Pinecone (+ time, tags, risk)
question ─► Gemini agent ─► search_frames (Pinecone: frame / crop / caption search, similarity thresholds, fused)
                          ├► count_objects (tracked objects, by class / colour / time)
                          └► get_alerts   (severity, kind, time)
          ─► Gemini looks at the returned frames, keeps only real matches, answers with citations [F#] / [A#]
```
* **MobileCLIP2-S0** was chosen after comparing it with CLIP ViT-B/32 on a labelled question set: better on every
  search type (nDCG@10 0.79 vs 0.52 on frames) at about a third of the memory.
* Demo footage is from Sept 2008; dates are shifted so its newest day shows as *yesterday*. Live analyses keep real time.
* Counts are tracked objects per clip — the same vehicle in two clips counts twice (no re-identification yet).
""")
