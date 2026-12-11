# Drone Security Analyst

Upload footage from a patrol drone. A local detector (YOLO26n fine-tuned on VisDrone + BoT-SORT tracking)
watches every frame; an AI vision model (Gemini) reviews only the moments that matter; alerts are raised after
the AI review, with the evidence frames.

- **Analyze** — upload a clip or pick a sample; get a one-line summary, prioritised alerts, evidence frames.
- **Evaluation** — does the detector save money without missing threats? (A: every frame → AI,
  B: detector only, C: detector → AI) on labelled real aerial clips.

Licence: AGPL-3.0 (uses Ultralytics). Sample clips: VIRAT Video Dataset, aerial subset
(DARPA Distribution A, public release) — Oh et al., CVPR 2011.

## Run locally
```
pip install -r requirements.txt
streamlit run prod_app.py
```
Put `GEMINI_API_KEY = "..."` in `.streamlit/secrets.toml` (never commit it).

## Pipeline
1. **YOLO26n fine-tuned on VisDrone** (`dronefreak/visdrone-yolo26n`, loaded from safetensors) + BoT-SORT tracking,
   vehicle colour from pixels, rules (civilian-coloured vehicle, loitering, crowd) → picks the moments worth a look.
2. **Vision-language model** (Gemini) captions only those frames, with the detector's findings and the mission as context.
3. **Alerts after the AI review:** rule + AI agrees → escalated; AI sees nothing → dismissed; one-line patrol summary.
