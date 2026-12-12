"""Retrieval agent: plain Gemini function-calling loop (no orchestrator) with 3 tools.

  search_frames  -> Pinecone (frame / crop / caption searches, per-unit thresholds, averaged fusion,
                    unique clip-seconds) ; top frames are shown to Gemini as images in the same turn,
                    so the ANSWER call also judges relevance (no separate judge call)
  count_objects  -> YOLO tracks (one row per tracked object; real KLV time)
  get_alerts     -> alerts.json of each analysed clip
Gemini cites frames as [F3] / alerts as [A1]; the UI shows only cited evidence.
"""
from __future__ import annotations

import base64
import json
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import httpx

import retrieval  # noqa: F401  (loads .env)
from missions import MILITARY_BASE
from retrieval import pinecone_store as P
from retrieval import search, telemetry
from retrieval.corpus import CLIPS_DIR, eval_run_dir, load_items
from retrieval.timeline import SITE_TZ, Timeline

SEV = {"none": 0, "low": 1, "medium": 2, "high": 3}
MAX_IMAGES = 12          # frames sent as images to Gemini per search; the rest go as text
CAP_RATIO, CAP_MIN, CAP_MAX = 0.05, 10, 40   # result cap = 5% of frames in scope, 10..40


# ------------------------------------------------------------------ data
STREAM_RUNS = Path("output/stream_runs")


def run_info(run: Path) -> dict:
    """namespace + clip name of a live-feed run (older runs: one namespace per run, clip = run name)."""
    try:
        log = json.loads((run / "stream_log.json").read_text())
    except (OSError, ValueError):
        log = {}
    return {"ns": log.get("namespace") or "upload-" + run.name, "clip": log.get("clip") or run.name}


def stream_runs(latest_per_clip: bool = True) -> list[Path]:
    """Live-feed runs that have indexed items (newest first). latest_per_clip: a clip that was run several
    times counts once (its newest run), so re-runs don't double the counts."""
    runs = sorted((d for d in STREAM_RUNS.glob("*") if (d / "items.jsonl").exists() and (d / "alerts.json").exists()),
                  reverse=True)
    if not latest_per_clip:
        return runs
    seen, out = set(), []
    for r in runs:
        key = (run_info(r)["ns"], run_info(r)["clip"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


class DemoData:
    """All searchable footage: the 10 labelled VIRAT demo clips (Pinecone ns "demo", times shifted so the newest
    day = yesterday) + any live-feed runs (ns "upload-<run>", real time, unshifted).
    Every record carries `disp` = display epoch (what the user sees) and `ns` = its Pinecone namespace."""

    def __init__(self, runs: list[Path] | tuple = (), demo: bool = True):
        """demo=False -> only the given live-feed runs (e.g. chat about the feed that is playing)."""
        items = load_items()
        self.demo = demo
        self.tl = Timeline([it["utc_epoch"] for it in items if it.get("utc_epoch")])
        self.ns_shift = {"demo": self.tl.shift}
        self.ns_clips = {}                 # shared namespace -> clips loaded from it (search filters on these)
        self.items, self.tracks, self.alerts, self.runs = [], [], [], []
        for it in (items if demo else []):
            self.items.append({**it, "ns": "demo", "disp": (it.get("utc_epoch") or 0) + self.tl.shift or None})
        sh = self.tl.shift
        idx_path = Path("output/retrieval/demo_index.json")      # compact, deployable (python -m retrieval.demo_index)
        if not demo:
            pass
        elif idx_path.exists():
            di = json.loads(idx_path.read_text())
            for tr in di["tracks"]:
                self.tracks.append({**tr, "disp_first": tr["utc_first"] and tr["utc_first"] + sh,
                                    "disp_last": tr["utc_last"] and tr["utc_last"] + sh})
            for a in di["alerts"]:
                self.alerts.append({**a, "disp": a["utc"] and a["utc"] + sh})
        for lab_path in ([] if (idx_path.exists() or not demo) else sorted(CLIPS_DIR.glob("*.events.json"))):
            clip = lab_path.name.replace(".events.json", "")
            lab = json.loads(lab_path.read_text())
            t0 = float(lab["source"]["t0"])
            recs = telemetry.load(telemetry.original_mpg(lab["source"]["video"]))
            disp = lambda t: ((telemetry.at(recs, t0 + t) or {}).get("utc_us", 0) / 1e6 + sh) if recs else None
            crun = eval_run_dir(clip)
            self._add_tracks_alerts(clip, crun, disp)
        for run in runs:
            self._add_run(Path(run))
        self.frames = {}                                   # (clip, second) -> frame item (VLM-reviewed preferred)
        for it in self.items:
            if it["kind"] == "frame":
                k = (it["clip"], int(it["t"]))
                if k not in self.frames or (it.get("vlm_reviewed") and not self.frames[k].get("vlm_reviewed")):
                    self.frames[k] = it
        self.has_crop = {(it["clip"], int(it["t"])) for it in self.items if it["kind"] == "crop"}
        self.has_cap = {k for k, it in self.frames.items() if it.get("caption")}

    def _add_tracks_alerts(self, clip, crun, disp):
        trk = json.loads((crun / "tracking.json").read_text()) if (crun / "tracking.json").exists() else {}
        for tr in trk.get("tracks", []):
            self.tracks.append({"clip": clip, "track": tr["id"], "class": tr["class"], "group": tr["group"],
                                "color": tr.get("color") or "", "first_s": tr["first_s"], "last_s": tr["last_s"],
                                "seen_s": tr.get("seen_s", 0), "disp_first": disp(tr["first_s"]),
                                "disp_last": disp(tr["last_s"])})
        al = json.loads((crun / "alerts.json").read_text()) if (crun / "alerts.json").exists() else {}
        for a in al.get("alerts", []):
            fid = a.get("frame_id")
            ev = crun / "frames" / f"frame_{fid:05d}.jpg" if fid is not None else None
            self.alerts.append({**a, "clip": clip, "disp": disp(a["t"]),
                                "evidence": str(ev).replace("\\", "/") if ev and ev.exists() else None})

    def _add_run(self, run: Path):
        """A live-feed run: items.jsonl (appended while streaming; last version of an id wins)."""
        info = run_info(run)
        ns, clip = info["ns"], info["clip"]
        self.ns_shift[ns] = 0
        self.ns_clips.setdefault(ns, set()).add(clip)
        by_id = {}
        for line in (run / "items.jsonl").read_text().splitlines():
            if line.strip():
                it = json.loads(line)
                by_id[it["id"]] = it
        its = list(by_id.values())
        if not its:
            return
        start = min(it["utc_epoch"] - it["t"] for it in its)
        for it in its:
            self.items.append({**it, "ns": ns, "disp": it["utc_epoch"]})
        self._add_tracks_alerts(clip, run, lambda t: start + t)
        self.runs.append({"run": run.name, "ns": ns, "start": start,
                          "end": max(it["utc_epoch"] for it in its)})

    def describe_time(self) -> str:
        s = self.tl.describe() if self.demo else f"Today is {datetime.now(SITE_TZ):%A %d %B %Y} (site time)."
        for r in self.runs:
            s += (f" Live-feed upload {r['run']} was processed {self.tl.fmt_disp(r['start'])} -> "
                  f"{Timeline.fmt_disp(r['end'])[-8:]} (real time, today or earlier).")
        return s

    def summary(self) -> str:
        cls = Counter(t["class"] for t in self.tracks)
        col = Counter(t["color"] for t in self.tracks if t["color"])
        span = {}
        for it in self.items:
            if it.get("disp"):
                lo, hi = span.get(it["clip"], (1e18, 0))
                span[it["clip"]] = (min(lo, it["disp"]), max(hi, it["disp"]))
        lines = [f"- {c} : {Timeline.fmt_disp(lo)} -> {Timeline.fmt_disp(hi)[-8:]}" for c, (lo, hi) in sorted(span.items())]
        return (f"{len(span)} clips / feeds:\n" + "\n".join(lines) +
                f"\nTracked object classes: {dict(cls)}\nVehicle colours seen: {dict(col)}")


# ------------------------------------------------------------------ helpers
def _thumb_b64(path: str, width: int = 384) -> str | None:
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode() if ok else None


def _in_range(utc, lo, hi):
    return utc is not None and (lo is None or utc >= lo) and (hi is None or utc <= hi)


# ------------------------------------------------------------------ tools
class Tools:
    def __init__(self, data: DemoData, embedder, model_key: str = P.MODEL):
        self.d, self.m, self.mk = data, embedder, model_key
        self.idx = P.index(create=False)
        self.evidence = {}          # "F3"/"A1" -> {"path", "label"}
        self._nf = self._na = 0

    DECLS = [
        {"name": "search_frames",
         "description": "Find footage frames matching a visual description (objects, colours, people, scenes, "
                        "activities). Returns frames with captions/detector tags; the top frames are also shown "
                        "to you as images so you can judge which ones really match.",
         "parameters": {"type": "object", "properties": {
             "query": {"type": "string", "description": "short visual description, e.g. 'red pickup truck near a hangar'"},
             "start": {"type": "string", "description": "optional ISO start time YYYY-MM-DDTHH:MM (site time)"},
             "end": {"type": "string", "description": "optional ISO end time YYYY-MM-DDTHH:MM (site time)"},
             "clip": {"type": "string", "description": "optional exact clip name to restrict to"}},
             "required": ["query"]}},
        {"name": "count_objects",
         "description": "Count objects tracked by the detector (one track = one object followed over time within a "
                        "clip). Use for 'how many' questions.",
         "parameters": {"type": "object", "properties": {
             "object_type": {"type": "string", "description": "use the GROUP 'person' (all people) or 'vehicle' "
                             "(all vehicles) unless the user names a specific type (car, van, truck, bus, motor, "
                             "bicycle, tricycle); omit for everything"},
             "color": {"type": "string", "description": "optional vehicle colour (red, grey, white, black, "
                       "military_green, blue, yellow, orange)"},
             "start": {"type": "string"}, "end": {"type": "string"}, "clip": {"type": "string"}}}},
        {"name": "get_alerts",
         "description": "List security alerts raised by the system (severity, kind, description, recommended action).",
         "parameters": {"type": "object", "properties": {
             "min_severity": {"type": "string", "enum": ["low", "medium", "high"]},
             "kind": {"type": "string", "description": "optional: vlm_risk, civilian_vehicle, loitering, crowd"},
             "start": {"type": "string"}, "end": {"type": "string"}, "clip": {"type": "string"}}}},
    ]

    def run(self, name: str, args: dict) -> tuple[dict, list[tuple[str, str]]]:
        """-> (json result for Gemini, [(ref, image path)] to show Gemini as images)"""
        return getattr(self, name)(**args)

    def search_frames(self, query, start=None, end=None, clip=None):
        lo, hi = Timeline.parse(start), Timeline.parse(end)
        qv = search.query_vec(self.m, self.mk, query)
        ranks = {u: [] for u in search.UNITS}
        for ns, shift in self.d.ns_shift.items():           # each namespace has its own time shift
            flt = {}
            if lo is not None or hi is not None:
                flt["utc_epoch"] = {k: v - shift for k, v in (("$gte", lo), ("$lte", hi)) if v is not None}
            if clip:
                flt["clip"] = {"$eq": clip}
            elif ns != "demo" and ns in self.d.ns_clips:          # shared namespace: only the loaded clips
                flt["clip"] = {"$in": sorted(self.d.ns_clips[ns])}
            for u in search.UNITS:
                ranks[u] += [(iid, s) for iid, s, _ in P.query(self.idx, qv, u, ns, 200, True, flt, self.mk)]
        for u in ranks:
            ranks[u].sort(key=lambda x: -x[1])
        key = lambda iid: (iid.split("|")[0], int(float(iid.split("|")[-1])))
        elig = lambda k, n: {"frame_img": True, "crop_img": k in self.d.has_crop, "caption": k in self.d.has_cap}[n]
        fused = search.rrf_avg(ranks, elig, key, top=10 ** 6)
        in_scope = sum(1 for k, it in self.d.frames.items()
                       if (not clip or k[0] == clip) and (lo is None and hi is None or _in_range(it.get("disp"), lo, hi)))
        cap = int(min(CAP_MAX, max(CAP_MIN, CAP_RATIO * in_scope)))
        matched_by = {}
        for u, r in ranks.items():
            for iid, s in r:
                matched_by.setdefault(key(iid), {}).setdefault(u, round(s, 3))
        out, imgs = [], []
        for k, _ in fused[:cap]:
            it = self.d.frames.get(k)
            if not it:
                continue
            self._nf += 1
            ref = f"F{self._nf}"
            when = Timeline.fmt_disp(it.get("disp"))
            self.evidence[ref] = {"path": it["path"], "label": f"{when} · {k[0]} @ {k[1]}s"}
            out.append({"ref": ref, "time": when, "clip": k[0], "second": k[1],
                        "caption": it["caption"][:300], "caption_source": it["caption_source"],
                        "detector": it.get("yolo_text", ""), "matched_by": matched_by.get(k, {})})
            if len(imgs) < MAX_IMAGES:
                imgs.append((ref, it["path"]))
        return ({"query": query, "frames_in_scope": in_scope, "returned": len(out),
                 "note": "Only frames above the similarity thresholds are returned; check the images - "
                         "a returned frame may still not match.", "frames": out}, imgs)

    def count_objects(self, object_type=None, color=None, start=None, end=None, clip=None):
        lo, hi = Timeline.parse(start), Timeline.parse(end)
        ot = (object_type or "").lower().strip()
        rows = [t for t in self.d.tracks
                if (not ot or ot in (t["class"], t["group"]) or (ot in ("people", "persons") and t["group"] == "person"))
                and (not color or (t["color"] == color.lower() and t["group"] == "vehicle"))   # colour = vehicles only
                and (not clip or t["clip"] == clip)
                and (lo is None and hi is None or _in_range(t["disp_first"], lo, hi))]
        return ({"total": len(rows), "by_class": dict(Counter(t["class"] for t in rows)),
                 "by_color": dict(Counter(t["color"] for t in rows if t["color"])),
                 "by_clip": dict(Counter(t["clip"] for t in rows)),
                 "first_seen": Timeline.fmt_disp(min((t["disp_first"] for t in rows if t["disp_first"]), default=None)),
                 "last_seen": Timeline.fmt_disp(max((t["disp_last"] for t in rows if t["disp_last"]), default=None)),
                 "note": "Counts are tracked objects per clip: the same vehicle seen in two clips counts twice "
                         "(no cross-clip re-identification yet); tracker ID switches can inflate counts slightly."},
                [])

    def get_alerts(self, min_severity=None, kind=None, start=None, end=None, clip=None):
        lo, hi = Timeline.parse(start), Timeline.parse(end)
        rows = [a for a in self.d.alerts
                if SEV.get(a["severity"], 0) >= SEV.get(min_severity or "low", 1)
                and (not kind or a["kind"] == kind) and (not clip or a["clip"] == clip)
                and (lo is None and hi is None or _in_range(a["disp"], lo, hi))]
        out, imgs = [], []
        for a in sorted(rows, key=lambda a: a["disp"] or 0):
            self._na += 1
            ref = f"A{self._na}"
            if a["evidence"]:
                self.evidence[ref] = {"path": a["evidence"], "label": f"{a['severity'].upper()} · {Timeline.fmt_disp(a['disp'])}"}
                if len(imgs) < 6:
                    imgs.append((ref, a["evidence"]))
            out.append({"ref": ref, "time": Timeline.fmt_disp(a["disp"]), "clip": a["clip"], "severity": a["severity"],
                        "kind": a["kind"], "status": a.get("status"), "detail": a.get("detail", "")[:300],
                        "action": a.get("action", ""), "repeats": a.get("count", 1)})
        return {"total": len(out), "alerts": out}, imgs


# ------------------------------------------------------------------ agent loop
SYSTEM = """You are the retrieval analyst of a drone security system. Answer questions about recorded patrol
footage using ONLY the tools. Mission context: {mission}

{timeline}
Data available:
{summary}

Rules:
- Always call a tool before answering; use start/end (YYYY-MM-DDTHH:MM, site time) for date questions.
- "How many" -> count_objects. "Show/find/was there" -> search_frames. Alerts/incidents -> get_alerts.
- search_frames returns candidates; LOOK at the images and use only frames that really match. If none match,
  say clearly that nothing in the footage matches and cite NOTHING (never cite frames as proof of absence).
- Cite evidence inline as [F3] or [A1]; cite only frames/alerts that support the answer.
- Mention count caveats from the tool notes when giving counts. Be concise: 1-4 sentences, then the citations."""


class Agent:
    def __init__(self, tools: Tools, model: str | None = None, max_rounds: int = 4, mission: str | None = None):
        self.tools, self.max_rounds = tools, max_rounds
        self.model = model or os.environ.get("AGENT_MODEL", "gemini-flash-lite-latest")
        self.key = os.environ.get("GEMINI_API_KEY", "")
        if not self.key:
            raise RuntimeError("GEMINI_API_KEY not set (add it to .env)")
        self.mission = mission or MILITARY_BASE
        self.reset()
        self.set_tools(tools)

    def set_tools(self, tools: "Tools"):
        """Swap in fresh data (e.g. a live feed that has grown) without losing the conversation."""
        self.tools = tools
        self.system = SYSTEM.format(mission=self.mission, timeline=tools.d.describe_time(), summary=tools.d.summary())

    def _call(self, contents):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {"systemInstruction": {"parts": [{"text": self.system}]}, "contents": contents,
                "tools": [{"functionDeclarations": Tools.DECLS}], "generationConfig": {"temperature": 0.2}}
        for attempt in range(5):
            r = httpx.post(url, json=body, headers={"x-goog-api-key": self.key}, timeout=120)
            if r.status_code in (429, 500, 503):
                self.retries.append(r.status_code)
                time.sleep(4 * 2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        r.raise_for_status()

    def reset(self):
        """Start a new conversation (full history is kept until reset)."""
        self.contents, self.evidence, self._nf, self._na = [], {}, 0, 0

    def ask(self, question: str) -> dict:
        """One turn. FULL HISTORY: every earlier question, tool call, tool result and image is re-sent."""
        try:
            return self._ask(question)
        finally:   # keep refs per conversation (tools object may be shared)
            self.evidence, self._nf, self._na = self.tools.evidence, self.tools._nf, self.tools._na

    def _ask(self, question: str) -> dict:
        t0 = time.time()
        self.tools.evidence, self.tools._nf, self.tools._na = self.evidence, self._nf, self._na
        self.retries = []
        contents = self.contents
        contents.append({"role": "user", "parts": [{"text": question}]})
        trace, usage = [], Counter()
        for _ in range(self.max_rounds + 1):
            resp = self._call(contents)
            for k, v in (resp.get("usageMetadata") or {}).items():
                if isinstance(v, int):
                    usage[k] += v
            cand = resp["candidates"][0]["content"]
            contents.append(cand)
            calls = [p["functionCall"] for p in cand.get("parts", []) if "functionCall" in p]
            if not calls:
                text = "".join(p.get("text", "") for p in cand.get("parts", []))
                return {"answer": text, "trace": trace, "evidence": self.tools.evidence,
                        "seconds": round(time.time() - t0, 1), "usage": dict(usage), "model": self.model, "retries": list(self.retries)}
            parts = []
            for c in calls:
                ts = time.time()
                try:
                    result, imgs = self.tools.run(c["name"], c.get("args", {}))
                except Exception as e:
                    result, imgs = {"error": f"{type(e).__name__}: {e}"}, []
                trace.append({"tool": c["name"], "args": c.get("args", {}), "ms": round(1000 * (time.time() - ts)),
                              "result": result})
                parts.append({"functionResponse": {"name": c["name"], "response": result}})
                for ref, path in imgs:
                    b = _thumb_b64(path)
                    if b:
                        parts += [{"text": f"Image {ref}:"}, {"inlineData": {"mimeType": "image/jpeg", "data": b}}]
            contents.append({"role": "user", "parts": parts})
        return {"answer": "(stopped: too many tool rounds)", "trace": trace, "evidence": self.tools.evidence,
                "seconds": round(time.time() - t0, 1), "usage": dict(usage), "model": self.model, "retries": list(self.retries)}


def cited_refs(answer: str) -> list[str]:
    """Refs cited in the answer: [F3], [F1, F2], [A1-A8] / [A1–A8] (ranges expanded), in order of appearance."""
    import re
    out = []
    for grp in re.findall(r"\[([^\]]+)\]", answer):
        for a, b in re.findall(r"([FA]\d+)(?:\s*[-–]\s*[FA]?(\d+))?", grp):
            if b:
                pre, n0 = a[0], int(a[1:])
                refs = [f"{pre}{i}" for i in range(n0, int(b) + 1)]
            else:
                refs = [a]
            out += [r for r in refs if r not in out]
    return out
