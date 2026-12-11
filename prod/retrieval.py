"""Retrieval Analyst — design of the search / Q&A layer (next phase, not live yet)."""
import streamlit as st

st.title("🔎 Retrieval Analyst")
st.markdown("<div class='hero'><b>Coming next:</b> ask questions about everything the drone has seen — "
            "<i>“show the red pickup near the hangar”, “when did people walk on the perimeter road?”, "
            "“how many civilian vehicles this week?”</i> — and get answers with the evidence frames.</div>",
            unsafe_allow_html=True)

q = st.text_input("Ask the footage", placeholder="e.g. red pickup parked next to military vehicles", disabled=True)
c = st.columns(3)
for col, ex in zip(c, ["red vehicle near the vehicle park", "people on foot on the perimeter road",
                       "all high alerts in the last patrol"]):
    col.button(ex, disabled=True, width="stretch")
st.caption("Preview only — search is designed but not enabled in this deployment (see why below).")

st.subheader("How it will work")
st.markdown("""
```
Analyze run ─► frames the AI reviewed ─► CLIP image embedding  ─┐
             └► AI captions + alerts  ─► text embedding        ─┼─► Pinecone (vectors + metadata)
             └► detector tracks (class, colour, time)  ─────────┘          │
                                                                           ▼
Question ─► Retrieval Analyst (LLM agent) ─► picks a tool ─► answer + cited frames & timestamps
```
""")
st.markdown("""
| Step | What happens |
|---|---|
| **1. Index** | After each analysis, every frame the AI reviewed is embedded with **CLIP** (image ↔ text in one space), and so is each tracked vehicle's best crop. Captions are embedded as text. |
| **2. Store** | Vectors go to **Pinecone** with metadata: clip, time, alert severity, vehicle colour/class, people count, caption, mission. |
| **3. Route** | The agent decides: **counting / stats** → structured query over the alert & track tables (vector search can't count); **find / describe** → vector search with metadata filters. |
| **4. Search** | Text query → CLIP text vector → Pinecone top-k, filtered by time / severity / colour → re-ranked with the caption match. |
| **5. Answer** | Top frames + captions go to Gemini, which answers and **cites frame IDs and timestamps**; frames are shown below the answer. |
""")

st.subheader("What gets stored per frame")
st.code("""{
  "id": "run_20261211_frame_12",
  "values": [512-d CLIP vector],
  "metadata": {
    "clip": "flight2tape3_4", "t": 22.6, "severity": "high", "alert": "civilian_vehicle",
    "vehicle_colours": ["red", "grey"], "people": 3, "risk": "high",
    "caption": "red pickup parked beside the hangar, two people walking nearby",
    "mission": "military facility"
  }
}""", language="json")

st.subheader("Design decisions")
st.markdown("""
- **Why CLIP + crops:** aerial objects are tiny — a whole-frame embedding sees “field with buildings”; a crop of
  the vehicle makes “red pickup” searchable. CLIP is zero-shot: new search terms need no retraining.
- **Why Pinecone:** managed vector store with metadata filtering; ~300 frames ≈ **10 MB** (vectors + metadata),
  far inside the free tier. Images stay in our storage; Pinecone holds only vectors + a pointer.
- **Why an agent, not plain RAG:** questions like *“how many…”* need exact counts from the structured log, not
  nearest neighbours — the agent chooses between SQL-style lookups and vector search.
- **Fixed-size context:** the agent never re-reads the whole video; it retrieves the few relevant frames plus a
  rolling summary, so it scales to days of footage.
""")

st.subheader("Why it isn't live in this deployment")
st.markdown("""
- **Memory, not compute:** CLIP adds ~0.6 GB RAM on top of the detector; the free host's limit makes the
  live demo unstable. Embedding cost itself is small (≈0.1–0.3 s per frame on CPU).
- **Planned fix:** embed images offline / at analysis time and push to Pinecone, so the app only needs the
  CLIP *text* encoder at query time — or use a hosted text-embedding API over captions (zero local memory).
- **Evaluation plan:** ~30 queries with known answers from the labelled clips → recall@5 for
  frame-only vs crops vs captions vs hybrid.
""")
