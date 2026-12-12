"""Embedding models behind one interface: embed_images(paths) / embed_texts(texts) -> L2-normalised float32.

Multimodal (image + text in one space), via open_clip, weights loaded ONLY from .safetensors:
  clip_b32        OpenAI CLIP ViT-B/32 (baseline)
  mobileclip2_s0  Apple MobileCLIP2-S0 (small, mobile)

Text-only (for captions):
  minilm          sentence-transformers all-MiniLM-L6-v2 (local, 22M params)
  gemini_text     Gemini gemini-embedding-001 via API (768-d), needs GEMINI_API_KEY
"""
from __future__ import annotations

import os
import time

import numpy as np

MULTIMODAL = {
    "clip_b32": ("ViT-B-32", "openai"),
    "mobileclip2_s0": ("MobileCLIP2-S0", "dfndr2b"),
}
TEXT_ONLY = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "gemini_text": "gemini-embedding-001"}
ALL = list(MULTIMODAL) + list(TEXT_ONLY)


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class OpenClipEmbedder:
    multimodal = True

    def __init__(self, key: str, device: str = "cpu"):
        import open_clip
        import torch
        from huggingface_hub import hf_hub_download
        from open_clip import pretrained as P

        name, tag = MULTIMODAL[key]
        cfg = P.get_pretrained_cfg(name, tag)
        repo = cfg["hf_hub"].rstrip("/")
        weights = hf_hub_download(repo, "open_clip_model.safetensors")   # never a pickle checkpoint
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            name, pretrained=weights, device=device, force_quick_gelu=cfg.get("quick_gelu", False),
            image_mean=cfg.get("mean"), image_std=cfg.get("std"),
            image_interpolation=cfg.get("interpolation"), image_resize_mode=cfg.get("resize_mode"))
        self.model.eval()
        self.tok = open_clip.get_tokenizer(name)
        self.torch, self.device, self.key = torch, device, key
        self.params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1)

    def embed_images(self, paths: list[str], batch: int = 32) -> np.ndarray:
        from PIL import Image
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(paths), batch):
                x = self.torch.stack([self.preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch]])
                out.append(self.model.encode_image(x.to(self.device)).float().cpu().numpy())
        return _norm(np.concatenate(out))

    def embed_texts(self, texts: list[str], batch: int = 64) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), batch):
                out.append(self.model.encode_text(self.tok(texts[i:i + batch]).to(self.device)).float().cpu().numpy())
        return _norm(np.concatenate(out))


class MiniLMEmbedder:
    multimodal = False

    def __init__(self, key: str = "minilm", device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(TEXT_ONLY["minilm"], device=device,
                                         model_kwargs={"use_safetensors": True})
        self.key = key
        self.params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1)

    def embed_texts(self, texts, batch: int = 64):
        return _norm(self.model.encode(texts, batch_size=batch))


class GeminiTextEmbedder:
    multimodal = False
    params_m = None

    def __init__(self, key: str = "gemini_text", dim: int = 768):
        self.api_key = os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY not set")
        self.key, self.dim = key, dim

    def embed_texts(self, texts, task: str = "RETRIEVAL_DOCUMENT", batch: int = 100):
        import httpx
        m = TEXT_ONLY["gemini_text"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:batchEmbedContents"
        out = []
        for i in range(0, len(texts), batch):
            reqs = [{"model": f"models/{m}", "content": {"parts": [{"text": t or " "}]},
                     "taskType": task, "outputDimensionality": self.dim} for t in texts[i:i + batch]]
            for attempt in range(5):
                r = httpx.post(url, json={"requests": reqs}, headers={"x-goog-api-key": self.api_key}, timeout=60)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2 ** attempt * 5)
                    continue
                r.raise_for_status()
                break
            else:
                r.raise_for_status()
            out += [e["values"] for e in r.json()["embeddings"]]
        return _norm(np.array(out))

    def embed_query(self, texts):
        return self.embed_texts(texts, task="RETRIEVAL_QUERY")


def load(key: str, device: str = "cpu"):
    if key in MULTIMODAL:
        return OpenClipEmbedder(key, device)
    if key == "minilm":
        return MiniLMEmbedder(key, device)
    if key == "gemini_text":
        return GeminiTextEmbedder(key)
    raise KeyError(key)
