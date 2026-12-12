"""Pinecone store for the retrieval index (MobileCLIP2-S0, 512-d, cosine).

Layout: ONE index "drone-frames"; namespaces "demo" (10 labelled VIRAT clips) and "upload-<session>".
Vector id = <item id>#img (frame / crop image) or <item id>#cap (frame caption text).
Metadata is flat; `unit` (frame_img / crop_img / caption) lets each search use its own threshold.
"""
from __future__ import annotations

import os

import numpy as np

import retrieval  # noqa: F401  (loads .env)
from retrieval import search

INDEX = "drone-frames"
DIM = 512
MODEL = "mobileclip2_s0"
_SUFFIX = {"frame_img": "#img", "crop_img": "#img", "caption": "#cap"}


def client():
    from pinecone import Pinecone
    key = os.environ.get("PINECONE_API_KEY", "")
    if not key:
        raise RuntimeError("PINECONE_API_KEY not set (.env or environment)")
    return Pinecone(api_key=key)


def index(create: bool = True):
    pc = client()
    if create and INDEX not in [i["name"] for i in pc.list_indexes()]:
        from pinecone import ServerlessSpec
        pc.create_index(INDEX, dimension=DIM, metric="cosine", spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    return pc.Index(INDEX)


def metadata(it: dict, unit: str) -> dict:
    m = {"unit": unit, "item_id": it["id"], "clip": it["clip"], "kind": it["kind"], "t": float(it["t"]),
         "t_src": float(it.get("t_src", it["t"])), "second": int(it["t"]), "path": it["path"],
         "time_source": it.get("time_source", "none")}
    if it.get("fp"):
        m["fp"] = it["fp"]                       # frame fingerprint (dHash) -> dedup of re-uploaded clips
    for k in ("utc_epoch", "lat", "lon", "alt_m"):
        if it.get(k) is not None:
            m[k] = float(it[k])
    if it["kind"] == "frame":
        m.update({"vlm_reviewed": bool(it["vlm_reviewed"]), "selection_reason": list(it["selection_reason"]),
                  "vlm_risk": it["vlm_risk"], "caption": it["caption"][:1500], "caption_source": it["caption_source"],
                  "classes": list(it["classes"]), "colors": list(it["colors"]), "rules_fired": list(it["rules_fired"]),
                  "n_person": int(it["n_person"]), "n_vehicle": int(it["n_vehicle"]), "max_conf": float(it["max_conf"])})
    else:
        m.update({"track_id": it["track_id"], "cls": it["cls"], "group": it["group"], "color": it["color"],
                  "conf": float(it["conf"])})
    return m


def upsert_unit(idx, items_by_id: dict, ids: list[str], vecs: np.ndarray, unit: str, namespace: str,
                batch: int = 100) -> int:
    n = 0
    for i in range(0, len(ids), batch):
        recs = [{"id": iid + _SUFFIX[unit], "values": vecs[j].tolist(), "metadata": metadata(items_by_id[iid], unit)}
                for j, iid in enumerate(ids[i:i + batch], start=i)]
        idx.upsert(vectors=recs, namespace=namespace)
        n += len(recs)
    return n


def existing_ids(idx, prefix: str, namespace: str) -> set[str]:
    """All vector ids in `namespace` starting with `prefix` (e.g. "<clip>|")."""
    return {v.id for page in idx.list(prefix=prefix, namespace=namespace) for v in page}


def fetch_meta(idx, ids: list[str], namespace: str, batch: int = 100) -> dict[str, dict]:
    out = {}
    for i in range(0, len(ids), batch):
        r = idx.fetch(ids=ids[i:i + batch], namespace=namespace)
        out.update({k: dict(v.metadata or {}) for k, v in r.vectors.items()})
    return out


def upload_local(items: list[dict], namespace: str = "demo", model_key: str = MODEL) -> dict:
    """Push the locally embedded vectors (output/retrieval/emb/<model>) to Pinecone."""
    idx, by_id, out = index(), {it["id"]: it for it in items}, {}
    for unit in search.UNITS:
        v, ids = search.load_unit(model_key, unit)
        if v is not None:
            out[unit] = upsert_unit(idx, by_id, ids, v, unit, namespace)
    return out


def query(idx, vec: np.ndarray, unit: str, namespace: str = "demo", top_k: int = 200, threshold: bool = True,
          flt: dict | None = None, model_key: str = MODEL) -> list[tuple[str, float, dict]]:
    f = {"unit": {"$eq": unit}, **(flt or {})}
    r = idx.query(vector=vec.tolist(), top_k=top_k, namespace=namespace, filter=f, include_metadata=True)
    floor = search.THRESHOLDS.get(model_key, {}).get(unit) if threshold else None
    return [(m.metadata["item_id"], float(m.score), m.metadata) for m in r.matches
            if floor is None or m.score >= floor]
