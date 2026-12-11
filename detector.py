"""Object detection + tracking (no VLM): YOLO26 + BoT-SORT.

Models
  - "visdrone-yolo26n": YOLO26-nano fine-tuned on VisDrone (aerial: small people/vehicles), 10 classes.
    Loaded SAFELY: we build the architecture from Ultralytics' yaml and load numbers-only
    `model.safetensors` (no pickle -> no third-party code runs). Weights: dronefreak/visdrone-yolo26n
    on Hugging Face (AGPL-3.0).
  - "coco-yolo26n": stock YOLO26-nano (COCO, 80 classes) from Ultralytics, for comparison.

Tracker: BoT-SORT, which includes camera-motion compensation (sparse optical flow) - needed
because the drone itself moves.
License: Ultralytics YOLO is AGPL-3.0 -> the deployed app's source must be public under AGPL.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

MODELS_DIR = Path("models")
VISDRONE_NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
                  "awning-tricycle", "bus", "motor", "others"]   # "others" is never trained (0 AP)
PERSON = {"pedestrian", "people", "person"}
VEHICLE = {"bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor",
           "motorcycle", "train", "boat"}
COCO_KEEP = [0, 1, 2, 3, 5, 7]            # person, bicycle, car, motorcycle, bus, truck


def ensure_visdrone_weights() -> Path:
    p = MODELS_DIR / "visdrone-yolo26n.safetensors"
    if not p.exists():
        import shutil
        from huggingface_hub import hf_hub_download
        MODELS_DIR.mkdir(exist_ok=True)
        shutil.copy(hf_hub_download("dronefreak/visdrone-yolo26n", "model.safetensors"), p)
    return p


@lru_cache(maxsize=2)
def load_model(name: str = "visdrone-yolo26n"):
    from ultralytics import YOLO
    if name == "coco-yolo26n":
        MODELS_DIR.mkdir(exist_ok=True)
        return YOLO(str(MODELS_DIR / "yolo26n.pt"))      # official Ultralytics release asset (auto-downloads)
    from safetensors.torch import load_file
    from ultralytics.nn.tasks import DetectionModel
    det = DetectionModel("yolo26n.yaml", nc=len(VISDRONE_NAMES), verbose=False)
    missing, unexpected = det.load_state_dict(load_file(str(ensure_visdrone_weights())), strict=False)
    real_missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if real_missing or unexpected:
        raise RuntimeError(f"weights don't match architecture: missing={real_missing[:5]} unexpected={unexpected[:5]}")
    det.names = dict(enumerate(VISDRONE_NAMES))
    det.eval()
    model = YOLO("yolo26n.yaml", task="detect")
    model.model = det
    return model
