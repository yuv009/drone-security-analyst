"""Experimental search over the retrieval corpus: exact, fuzzy, BM25, semantic (+ RRF fusion).

Embeddings live locally: output/retrieval/emb/<model>/<unit>.npy (+ <unit>_ids.json, info.json)
Units:  frame_img  (frame images, multimodal models)
        crop_img   (object crops, multimodal models)
        caption    (frame text = VLM caption, or YOLO template line when the VLM never saw the frame)
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from retrieval import embedders
from retrieval.corpus import OUT as CORPUS, load_items

EMB = Path("output/retrieval/emb")
UNITS = ("frame_img", "crop_img", "caption")
# Minimum cosine similarity per unit, calibrated 2026-12-12 on the VIRAT sheet (14 answerable + 6 no-answer Qs):
# kept >=1 right answer for 100% / 92% / 100% of questions; emptied 33% / 67% / 83% of no-answer questions.
# Noise filter only - on images junk scores as high as real answers, so "nothing matches" needs the Gemini judge.
THRESHOLDS = {"mobileclip2_s0": {"frame_img": 0.19, "crop_img": 0.23, "caption": 0.72}}
STOP = set("a an the of on in at to and or with near by is are was were any some show me find frames frame "
           "where there that this from for".split())


# ---------------- text of an item (what lexical search sees)
def item_text(it: dict) -> str:
    if it["kind"] == "crop":
        txt = f"{it.get('color', '')} {it.get('det_color', '')} {it['cls']} {it['group']}"
    else:
        txt = " ".join([it.get("caption", ""), it.get("yolo_text", ""), " ".join(it.get("classes", [])),
                        " ".join(it.get("colors", [])), " ".join(it.get("rules_fired", []))])
    return txt.replace("_", " ")


def tokens(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


# ---------------- lexical
def search_exact(items, query, k=50):
    q = set(tokens(query))
    if not q:
        return []
    out = []
    for it in items:
        toks = set(tokens(item_text(it)))
        s = len(q & toks) / len(q)
        if s > 0:
            out.append((it["id"], s))
    return sorted(out, key=lambda x: -x[1])[:k]


def _fuzzy_word(w, toks, cache):
    key = (w, toks)
    if key not in cache:
        cache[key] = max((SequenceMatcher(None, w, t).ratio() for t in toks), default=0.0)
    return cache[key]


def search_fuzzy(items, query, k=50, min_ratio=0.75):
    q = tokens(query)
    if not q:
        return []
    cache, out = {}, []
    for it in items:
        toks = tuple(sorted(set(tokens(item_text(it)))))
        r = [_fuzzy_word(w, toks, cache) for w in q]
        s = sum(x for x in r if x >= min_ratio) / len(q)
        if s > 0:
            out.append((it["id"], s))
    return sorted(out, key=lambda x: -x[1])[:k]


class BM25:
    def __init__(self, items, k1=1.5, b=0.75):
        self.ids = [it["id"] for it in items]
        self.docs = [Counter(tokens(item_text(it))) for it in items]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def search(self, query, k=50):
        q = tokens(query)
        out = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for w in q:
                f = d.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            if s > 0:
                out.append((self.ids[i], s))
        return sorted(out, key=lambda x: -x[1])[:k]


# ---------------- embeddings (local store)
def unit_items(items, unit):
    if unit == "frame_img":
        return [it for it in items if it["kind"] == "frame"]
    if unit == "crop_img":
        return [it for it in items if it["kind"] == "crop"]
    if unit == "caption":
        return [it for it in items if it["kind"] == "frame" and it.get("caption")]
    raise KeyError(unit)


def units_for(model_key):
    return UNITS if model_key in embedders.MULTIMODAL else ("caption",)


def embed_unit(model, model_key, items, unit, on_progress=None, batch=32):
    sub = unit_items(items, unit)
    t = time.time()
    vecs = []
    for i in range(0, len(sub), batch):
        chunk = sub[i:i + batch]
        if unit == "caption":
            vecs.append(model.embed_texts([it["caption"] for it in chunk]))
        else:
            vecs.append(model.embed_images([it["path"] for it in chunk]))
        if on_progress:
            on_progress(min(1.0, (i + len(chunk)) / len(sub)))
    v = np.concatenate(vecs) if vecs else np.zeros((0, 1), np.float32)
    secs = time.time() - t
    d = EMB / model_key
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{unit}.npy", v)
    (d / f"{unit}_ids.json").write_text(json.dumps([it["id"] for it in sub]))
    info = json.loads((d / "info.json").read_text()) if (d / "info.json").exists() else {}
    info[unit] = {"n": len(sub), "dim": int(v.shape[1]) if len(v) else 0, "seconds": round(secs, 1),
                  "ms_per_item": round(1000 * secs / max(1, len(sub)), 1), "mb": round(v.nbytes / 1e6, 2)}
    info["params_m"] = getattr(model, "params_m", None)
    (d / "info.json").write_text(json.dumps(info, indent=1))
    return info[unit]


def load_unit(model_key, unit):
    d = EMB / model_key
    if not (d / f"{unit}.npy").exists():
        return None, None
    return np.load(d / f"{unit}.npy"), json.loads((d / f"{unit}_ids.json").read_text())


def embedded_units(model_key):
    return [u for u in UNITS if (EMB / model_key / f"{u}.npy").exists()]


def query_vec(model, model_key, query):
    if model_key == "gemini_text":
        return model.embed_query([query])[0]
    return model.embed_texts([query])[0]


def search_semantic(model, model_key, unit, query, k=50, qv=None, threshold: bool = False):
    v, ids = load_unit(model_key, unit)
    if v is None:
        return []
    qv = query_vec(model, model_key, query) if qv is None else qv
    s = v @ qv
    top = np.argsort(-s)[:k]
    floor = THRESHOLDS.get(model_key, {}).get(unit) if threshold else None
    return [(ids[i], float(s[i])) for i in top if floor is None or s[i] >= floor]


def rrf_avg(rankings: dict[str, list[tuple[str, float]]], eligible, key, k: int = 60, top: int = 50):
    """RRF averaged over the lists a result COULD appear in.
    eligible(unit_key, list_name) -> bool  (e.g. a frame with no YOLO crops can't be in the crop list,
    so missing from it is not counted against it)."""
    score, cand = Counter(), set()
    for name, r in rankings.items():
        seen = set()
        for rank, (iid, _) in enumerate(r):
            u = key(iid)
            if u in seen:
                continue
            seen.add(u)
            cand.add(u)
            score[u] += 1.0 / (k + rank + 1)
    out = {u: score[u] / max(1, sum(eligible(u, n) for n in rankings)) for u in cand}
    return sorted(out.items(), key=lambda x: -x[1])[:top]


def rrf(rankings: list[list[tuple[str, float]]], k: int = 60, top: int = 50, key=None):
    """Reciprocal Rank Fusion. `key` maps an item id to the unit to fuse on (e.g. clip|second)."""
    score = Counter()
    for r in rankings:
        seen = set()
        for rank, (iid, _) in enumerate(r):
            u = key(iid) if key else iid
            if u in seen:
                continue
            seen.add(u)
            score[u] += 1.0 / (k + rank + 1)
    return score.most_common(top)
