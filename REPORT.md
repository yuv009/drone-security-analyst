# Drone Security Analyst — Report

**Live app:** [APP LINK] · **Code:** https://github.com/yuv009/drone-security-analyst · **Video:** [VIDEO LINK]
FlytBase AI Engineer assignment · Yuvraj · 10–11 Dec 2026

---

## 1. Summary

A security agent for a patrol drone. A small on-device detector watches **every** frame; an AI vision model
reviews **only** the moments the detector flags; alerts are raised **after** the AI review, each with evidence
frames, severity and a recommended action, plus a one-sentence patrol summary.

**Headline result** (10 labelled real aerial clips): putting the detector in front of the AI cut the frames sent to
the AI by **64%** and tokens by **61%** with **no loss in recall (0.94 → 0.94)**. On clips with nothing to report it
sent 1–2 frames instead of 30. The trade-off: false alarms rose from 0 to 0.6 per minute (3 alerts in 5 minutes).

---

## 2. Feature spec — value to a property owner

**Problem.** A docked drone can patrol a property all day, but nobody watches hours of aerial video, and sending
every frame to a vision AI costs too much to run continuously.

**Value.** The owner gets a short, prioritised list of things worth attention ("red civilian pickup parked by the
hangar at 0:22 — send drone closer"), each backed by the frames that prove it, instead of raw footage.

**Key requirements**
1. **Don't miss threats, don't cry wolf.** Every alert is checked by the AI before it reaches a person; the
   detector alone may only propose. Measured by recall and false alarms per minute (section 8).
2. **Cost scales with activity, not with hours of video.** Quiet footage must cost almost nothing; the AI is
   called only when the detector sees something relevant to the mission.
3. **Every alert is explainable.** Severity, what happened, why it was decided (rule / AI / both), the recommended
   action and the evidence frames with the detector's boxes and the AI's caption.

**Mission-driven.** What counts as "abnormal" is written in plain text per site (here: a military facility where
civilian vehicles and people on foot are not expected). The same pipeline serves a warehouse or a farm by changing
the mission text.

---

## 3. Approach and design

### 3.1 Pipeline

```
 Drone video ──► ① PERCEPTION (local, every frame, free)
                   YOLO26n fine-tuned on VisDrone ──► BoT-SORT tracker (camera-motion compensated)
                   └─ per vehicle: colour from pixels   └─ per track: ID, class, dwell time
                   └─ rules: civilian-coloured vehicle · new person · loitering · crowd
                              │
                              ▼  only the flagged moments (+1 routine frame / 30 s)
                 ② AI REVIEW (Gemini, 5 frames per request, 5 requests in parallel)
                   prompt = mission text + per-frame detector hints ("3 car (2 grey, 1 red)")
                   output = JSON per frame: scene, objects, security notes, risk none/low/medium/high
                              │
                              ▼
                 ③ ALERTS (decided after the AI has looked)
                   AI risk medium/high ............................ alert
                   rule fired + AI agrees ......................... confirmed, severity +1
                   rule fired + AI sees nothing ................... dismissed (logged, no alert)
                   civilian vehicle rule .......................... medium at least
                   same alert type within 10 s .................... merged
                              │
                              ▼
                 ④ OUTPUT: one-sentence summary · alerts by severity · evidence frames · action
```

### 3.2 Architecture — data pipeline, storage, alerting

```
 Upload / sample clip ─► convert to browser MP4 (ffmpeg H.264) ─► run folder per analysis
     run folder:  tracking.json   (tracks, rule events, frame selection, stats)
                  frames/*.jpg + keyframes.json  (frames sent to the AI, detector boxes, hints)
                  descriptions.jsonl  (AI JSON per frame)      alerts.json  (alerts + dismissed)
                  summary.json  (one-line + paragraph)         meta.json   (cost, timings, settings)
     experiment log: process logs/experiments.jsonl + one readable .log per run (every run, even crashes)
 Streamlit app ─► Analyze (upload → alerts → evidence) · Evaluation · Retrieval Analyst (design)
```

Storage is plain files per run (JSON/JSONL + JPEG) — simple, inspectable, and every number in this report can be
traced back to a run folder. The next phase (section 10) adds a vector index (Pinecone) and a structured
store for cross-patrol memory.

### 3.3 How the design evolved (decisions, in order)

| # | Decision | Why |
|---|---|---|
| 1 | Real video + vision AI instead of text-only simulated frames | The brief allows simulation; real footage makes the results meaningful. |
| 2 | Sample 1 frame/s, drop near-duplicates by **share of changed pixels** | Aerial objects are small; a mean-difference score washes a walking person out. |
| 3 | Club several frames into **one** AI request | Free tiers limit requests/day, not images; 5 frames per request = 5× fewer requests and cross-frame context. |
| 4 | **Assumption:** the feed comes from the drone's own moving camera | Anything motion-based must cancel the drone's own movement first. |
| 5 | Motion gate (optical flow + homography + frame differencing) as the first filter | Cheap (~4 ms/frame). Worked on quiet flights (86% saving) but fired on 89% of a busy clip — motion ≠ relevance. |
| 6 | Replaced the motion gate with **object detection + tracking** | Triggers on *what* is there (a new person, a civilian vehicle), not on any change in pixels. |
| 7 | **Military-facility mission + vehicle colour rule** | VIRAT footage is real airborne video of a US Army training site; olive vehicles are normal, bright civilian colours are not. |
| 8 | Alerts decided **after** the AI review | Detector proposes, AI confirms or dismisses — fewer false alarms than rules alone, cheaper than AI alone. |
| 9 | Separate clean production app; experiments stay in a "lab" app | Reviewers see a product; the lab keeps full transparency for the process. |

---

## 4. Assumptions — data and models

**Feed.** Footage comes from the drone's camera while it flies or hovers at waypoints (not fixed CCTV).

**Datasets**

| Dataset | Used for | Why / caveat |
|---|---|---|
| **VIRAT aerial** (21 flights, ~5 min each) | Main demo + evaluation | Real airborne video of a military training facility. Each file carries **real flight telemetry** (KLV metadata, ~30 records/s: UTC time, aircraft GPS & altitude ~1 km, camera field of view, ground coordinates of the frame corners). 2008 SD video (720×480): people are a few pixels tall. No annotations → we labelled clips ourselves. |
| **VisDrone** (14 busy sequences) | Detector accuracy (counting vs ground truth) and setting comparison | Drone footage with per-frame object labels. Clips are short (≤33 s). |
| **DCSASS** (CCTV crimes, 520 merged videos) | Early sanity check only | Has time-stamped crime labels, but is **static CCTV, not drone** — a domain gap, so it is not used for the headline evaluation. |
| HF aerial drone video, VIRAT ground (not downloaded: 111 GB, static cameras) | Exploration | — |

**Models**

| Model | Role | Choice |
|---|---|---|
| **YOLO26-nano fine-tuned on VisDrone** (`dronefreak/visdrone-yolo26n`) | Detector | Trained on drone imagery (small objects from above); ~2.5 M parameters, runs on CPU. Loaded from **safetensors** (numbers only) instead of a pickle `.pt` file, so no third-party code executes. |
| **BoT-SORT** | Tracker | Built-in camera-motion compensation — essential on a moving drone. |
| **Gemini Flash-Lite** (`gemini-flash-lite-latest`) | Vision AI | Largest free quota, ~2.3–5.9 s per 5-frame request in our runs, strict JSON output. Groq (open-weight models) wired in as a swappable fallback; an offline mock for tests. |

---

## 5. Tool choices

- **Detector + tracker instead of a motion filter.** Measured: the motion gate saved 86% of AI calls on a quiet
  flight but only 3–18% on busy footage, because everything moves. Tracking gives semantics ("new person",
  "red pickup") and stable IDs for dwell time and de-duplication.
- **Detector settings — one change at a time.** On VisDrone clips with ground truth, each change was tested alone
  against the default (input 640, confidence 0.25, no tiling):

  | Change | Intersection (people error/frame) | Mixed scene | Dense crowd | Speed |
  |---|---|---|---|---|
  | **Default** | **5.1** | **7.0** | 11.4 | ~50–77 ms/frame |
  | Confidence 0.35 | 14.0 | 8.7 | 28.1 | same |
  | Input 960 | 13.2 | 12.8 | **8.8** | ~1.6× slower |
  | 2×2 tiles | 26.5 | 16.4 | 22.5 | ~5× slower |

  The default won everywhere except dense crowds (where 960 helps), so it was kept.
- **Vehicle colour from pixels, not a model.** YOLO has no colour or "military" class. Dominant colour of the box
  centre (HSV statistics) costs ~1 ms, needs no training data, and maps olive/green → military, bright
  red/orange/yellow/blue → civilian. Grey/black/white are treated as base vehicles (shadows and glare make them
  ambiguous). Checked by eye on a 5-min flight: 11 of 16 colour triggers were real civilian vehicles; the 5 errors
  were red roofs and white cars on red ground.
- **Gemini over a self-hosted VLM.** Free hosting can't run a capable open VLM; Gemini's free tier plus batching
  covers the demo. Groq is wired in for an open-model comparison.
- **Agent design: deterministic rules + AI judgement.** Rules are testable and guarantee a baseline; the AI adds
  context (a red car parked by a hangar vs a red roof) and can dismiss rule hits. Severity and actions are fixed
  mappings, so behaviour is predictable.
- **CLIP over BLIP (for the retrieval phase).** CLIP puts images and text in one space, so a text query searches
  frames directly and new search terms need no retraining; BLIP's strength is captioning, which Gemini already does.
- **Pinecone (planned) over Chroma/FAISS.** Managed, metadata filtering during search, free tier ample
  (~10 MB per 300 frames). Images stay in our storage.
- **Hosting: Streamlit Community Cloud.** Hugging Face now requires a paid plan for Docker/Gradio Spaces on CPU;
  Vercel cannot run a long-lived Streamlit server or fit PyTorch. Streamlit Cloud is free and fits a CPU YOLO-nano.

---

## 6. Testing

**How the system was tested**

| Layer | Test |
|---|---|
| Alert logic | 5 unit tests: AI high risk → alert; rule + AI agrees → escalated; rule + AI sees nothing → dismissed; rule without AI frame → low "unverified"; 10 s merge. |
| Pipeline | Offline mock vision model for end-to-end runs without API calls; headless UI tests of every page. |
| Every real run | Logged automatically (settings, requests, retries, latency, tokens, status — including crashes): 30 pipeline runs, 10 motion-gate runs, 6 tracker runs. |
| Detector | Counting error vs VisDrone ground truth; one-change-at-a-time setting comparison. |
| System | A vs C evaluation on labelled clips (no detector vs detector → AI) (section 8). |

**Changing inputs**
- **Footage types:** quiet fields, forest, vehicle yards, busy roads, dense crowds, CCTV crime clips, foggy and
  zoomed-out segments.
- **Deliberate traps in the evaluation set:** red-roofed buildings (colour-rule bait), a dark SUV driving on a
  base road (normal traffic), a military vehicle crossing fields, pure forest. All three "nothing to report" clips
  produced **zero alerts** in every set-up.
- **Black-and-white infrared segments** were excluded from evaluation (colour rule cannot work on them); flagged
  as a limitation.
- **Clip selection was random and labels were made independently of the detector** (AI-assisted from contact
  sheets, then checked by a human) — letting the detector choose its own test clips would make the evaluation
  circular.

**Emergency / failure scenarios**
- **Civilian near military assets** → high alert, action "Notify guard now; send drone closer / hover and record".
- **Free-tier quota exhausted** → the run still completes, the app states how many frames the AI could not
  review, and detector alerts remain. (No HTTP 429 occurred in our 30 logged runs at 5 parallel requests.)
- **Retired AI model** (Google withdrew `gemini-2.5-flash-lite` mid-project → HTTP 404 on every call) →
  default now picks the newest available Flash-Lite automatically and failures are shown in the UI.
- **Crash found and fixed:** a logging name clash crashed the alert stage on the first real run.

---

## 7. Results — example frame descriptions and agent recommendations

Real outputs from the evaluation runs (set-up C, Gemini Flash-Lite).

**Clip: red pickup and dark-red SUV by a hangar, people on foot**

> **Detector hint (frame 0, 0.0 s):** `5 car (4 grey, 1 red), 1 pedestrian; rule fired: red car #1 — not a military colour (100% of sightings)`
> **AI caption:** *scene* "military facility compound aerial view with warehouse, helipad, and vehicles" ·
> *objects* bright red car, parked, near warehouse; grey/olive military vehicle, parked, in front of warehouse door ·
> *notes* "A non-standard bright red civilian car is parked on the military base near base facilities,
> representing a medium-risk security concern." · *risk* **medium**
>
> **Alert:** 🔴 HIGH · 0:00.4 · Civilian vehicle on base · *confirmed* (rule + AI agree) ·
> **Action:** Notify guard now; send drone closer / hover and record.

**Clip: tanks, then a red pickup and a person in the yard**

> **Frame 1 (4.2 s)** detector: `1 car (military_green), 1 motor (grey)` → AI: "Multiple military vehicles and tanks
> present; standard base operations." · risk **none** → no alert.
> **Frame at 24.8 s** → 🔴 HIGH · Civilian vehicle · *confirmed*: "A civilian-style bright red pickup truck is
> operating on the military base near buildings, representing an unauthorized vehicle type."
> **Frame at 5.2 s** → 🔴 HIGH · AI risk: "Person detected standing near military vehicles…" — this one was **not
> labelled** as a threat: at this resolution the AI cannot tell a soldier from a civilian, so the mission text
> ("civilian near military vehicles = high") makes it over-cautious. This is the main source of false alarms.

**Clip: fields and a red-roofed building (nothing to report)**

> Detector: nothing → 2 routine frames only. AI: "aerial view of a military facility perimeter showing roads, open
> green fields, and forested areas — no unauthorized personnel or vehicles detected." → **no alert**.

**Full 5-minute flights (no labels, cost only):** the detector selected 152 of 621, 117 of 621 and 55 of 311
candidate frames → **75–82% fewer AI frames** on long patrol footage.

---

## 8. Evaluation

Three questions, each measured on real footage and shown live on the app's **Evaluation** page:
(8.1) does the detector save AI cost without missing threats, (8.2) which search finds the right footage,
(8.3) what the live pipeline actually spends.

### 8.1 Detector filter — does it save money without missing threats?

**Set-ups** (same 10 clips, 30 s each, 17 labelled events, 3 clips with nothing to report):
**A** every second → AI (no detector) · **C** detector → AI (ours).
**Detected** = an alert of severity ≥ medium within ±2 s of a labelled event. **False alarm** = any other
medium/high alert.

| | A · No detector | **C · Detector → AI** |
|---|---|---|
| Recall | 0.94 | **0.94** |
| Precision | 1.00 | 0.84 |
| False alarms / min | 0.0 | 0.6 |
| Quiet clips with no alert | 3/3 | 3/3 |
| Time to detect | 0.9 s | **0.4 s** |
| Frames sent to AI | 300 | **109 (−64%)** |
| API requests | 60 | **26 (−57%)** |
| Tokens | 402 k | **156 k (−61%)** |
| Processing time | 154 s | 119 s |

**Reading it**
- **Same recall at ~40% of the cost.** Savings are largest on quiet footage (1–2 frames instead of 30), which
  dominates real patrols — consistent with the 75–82% savings on full flights.
- **The price is false alarms** (precision 0.84): 3 extra alerts in 5 minutes. Two are a red vehicle seen ~8 s
  before its labelled moment (possibly a labelling gap); one is a person near tanks the AI could not identify as
  military. Fix: require the AI to independently describe the civilian object, and lower severity when unsure.
- **Faster:** the detector flags a vehicle the moment it appears (0.4 s vs 0.9 s).

**Limitations.** Small sample (10 clips, 5 min); lenient matching (any medium/high alert overlapping an event
counts); 2008 SD footage from ~1 km; infrared segments excluded; labels AI-assisted and human-checked; dollar
cost not reported because free-tier pricing was not verified — token counts are the solid measure.

### 8.2 Search — which method finds the right footage?

A question sheet (14 plain-English questions about the demo patrols, e.g. *"red pickup truck"*, *"people walking
near the vehicles"*) with correct moments taken from the human event labels. Each method ranks the 1-second frames.
**nDCG@10** = quality of the top-10 ranking (main metric); **Hit@5** = questions with a right frame in the top 5;
**MRR** = how high the first right frame is.

| Method | What is searched | nDCG@10 | Hit@5 | MRR |
|---|---|---|---|---|
| Exact keyword match | captions | 0.48 | 0.79 | 0.57 |
| Fuzzy keyword match | captions | 0.55 | 0.79 | 0.57 |
| BM25 (keyword ranking) | captions | 0.68 | 0.79 | 0.71 |
| CLIP ViT-B/32 | whole frame | 0.52 | 0.79 | 0.67 |
| CLIP ViT-B/32 | all three fused | 0.59 | 0.93 | 0.80 |
| MobileCLIP2-S0 | whole frame | 0.79 | 0.93 | 0.85 |
| MobileCLIP2-S0 | object crops | 0.72 | 0.86 | 0.82 |
| MobileCLIP2-S0 | captions | 0.69 | **1.00** | **0.89** |
| **MobileCLIP2-S0** | **all three fused** | **0.80** | 0.86 | 0.87 |

**Reading it**
- **MobileCLIP2-S0 wins on every search type** and is ~3× smaller in memory than CLIP (~200 MB vs ~600 MB), so
  it runs on the free CPU host — no GPU or extra server.
- **Searching the pictures beats searching the words** (0.79 vs BM25 0.68): captions miss things the VLM didn't
  mention, and most frames never go to the VLM at all.
- **The app uses all three, fused**, with a minimum similarity per list so unrelated questions ("naked person")
  return nothing instead of the closest junk; the Gemini agent then looks at the frames and keeps real matches.

**Limitations.** 14 questions with draft labels; frames outside a labelled window that also match count as
wrong (lowers every score a little); 2008 SD footage. Next: high-resolution VisDrone clips and a larger,
independently written question set.

### 8.3 Live pipeline — what it actually spends

Measured on the live analysis runs (clip replayed as a live feed; detector on every frame, only selected frames
to the AI). Baseline = one frame per second to the AI.

| Run | Length | Video frames | Sent to AI | vs 1 frame/s | Tokens (vs est. at 1 frame/s) |
|---|---|---|---|---|---|
| Neighbourhood flyover (fireworks mission) | 120 s | 2,880 | 36 | −70% | 62 k (~207 k) |
| Red car, military base | 30 s | 900 | 13 | −57% | 20 k (~46 k) |
| Forest, nothing to report | 30 s | 899 | 1 | −97% | 2 k (~50 k) |

- **The AI saw ~1% of the video's frames.** Quiet footage costs almost nothing (1 frame in 30 s); busy footage or
  a mission that needs the AI to watch for things the detector can't see (fire, smoke) costs more — the
  Commander shortened the AI check-in to every 5–10 s for the fireworks mission, which was 21 of its 36 frames.
- **Re-runs are not re-indexed.** Each frame and crop is stored under *clip name + timestamp* with a picture
  fingerprint; a second run of the same clip skipped 63 of 73 embeddings (only the new AI captions were added),
  and a longer version of a clip only indexed the new seconds. A different video with the same file name is
  recognised by its fingerprint and stored separately.

---

## 9. AI tool usage

- **Claude Code (in VS Code) was the main build partner.** It wrote most of the code — frame extraction,
  the Gemini/Groq clients, the motion gate, the detector/tracker integration, the alert logic, the evaluation
  harness, both Streamlit apps — ran the experiments in the terminal, read the logs and reported results. I
  directed the decisions and corrected course, for example:
  - I set the **drone-feed assumption**, which forced ego-motion compensation into every motion step.
  - When the motion gate fired on everything, I asked for **alternatives to the VLM-only design**; a suggestion
    from another chat (YOLO26n + tracking) was adopted, with the **AGPL licence** flagged.
  - When a combined settings change looked bad, I pushed back ("compare each with the default") → the
    **one-change-at-a-time** comparison that justified keeping the default.
  - I proposed the **military-facility scenario** and the **colour rule** (olive = normal, bright = civilian),
    and insisted on **excluding black-and-white clips** and replacing an overlapping test clip.
  - I insisted on a **separate production interface** and on **not** shipping the experimental code.
- **Claude** also reviewed evaluation clips visually (contact sheets, one frame every 4 s) to propose labels,
  which I then checked and corrected in the labelling tool — and kept the detector out of clip selection so the
  test is not circular.
- **Gemini** is the vision model inside the product and writes the one-sentence patrol summary.
- **Mistakes AI made that I caught:** an old result shown as new (before the colour rule existed); a server
  restart that killed a running analysis; the public repo first created under the wrong GitHub account
  (moved to the right one).

---

## 10. Next steps (with more time)

1. **Retrieval Analyst (designed, in the app as a preview):** CLIP embeddings of reviewed frames and vehicle
   crops in Pinecone with metadata (time, severity, colour, caption); an agent sends counting questions to the
   structured log and "find" questions to vector search, answering with cited frames. Blocked only by the free
   host's memory — fix by embedding at analysis time and running just the text encoder online.
2. **Mission agent:** turn the owner's plain-text site description into the mission prompt, rule settings and
   colour/zone policy automatically.
3. **True streaming:** overlap detection and AI review (queue of 5-frame batches), live alerts while the drone
   flies; two-phase alerts (provisional from rules instantly → confirmed/dismissed by the AI).
4. **Use the real telemetry:** VIRAT's frame-corner GPS gives a pixel → ground mapping, so zones (vehicle park,
   perimeter) become geofences that work on a moving camera, and dwell time is measured on the ground.
5. **Cross-patrol memory:** SQLite of tracks/alerts per waypoint; compare each pass with the previous ones
   ("same grey van as 20 minutes ago").
6. **Better models:** larger VisDrone YOLO (s/m) and fine-tuning on military vs civilian vehicles — CLIP
   zero-shot labels can bootstrap the training set. Compare Gemini against open-weight VLMs on Groq on the same
   clips.
7. **Bigger evaluation:** more clips, stricter object-level matching, a user-uploaded labelled dataset.

---

## 11. New tools and things I had to learn

- **Ultralytics YOLO26 + BoT-SORT** (tracking with camera-motion compensation; driving the tracker manually to
  keep every detection), **safetensors** loading instead of pickle.
- **Aerial video telemetry (KLV / MISB-style metadata)** — decoding GPS, altitude, field of view and frame
  corners from the VIRAT files.
- **Gemini API:** multi-image requests, JSON output, token accounting, model deprecation; async batching with
  rate-limit retries.
- **OpenCV ego-motion** (optical flow + RANSAC homography) for the motion gate.
- **ffmpeg** (H.264/yuv420p for browser playback, frame-accurate cuts, full-range colour fixes).
- **Streamlit** multipage apps and headless testing; **Streamlit Community Cloud** deployment, and Hugging Face
  Spaces' new paid requirement.
- **Vector databases** (Pinecone vs Chroma vs FAISS, index types, metadata filtering) and **CLIP** zero-shot
  retrieval for the next phase.
- **Evaluation design:** random clip sampling, independent labels, A vs C comparison, honest limitations.
