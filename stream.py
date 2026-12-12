"""EXPERIMENTAL streaming pipeline: a clip is "played" as a live feed and processed while it plays.

  clock (1x/2x/5x) ─► ① YOLO + BoT-SORT, every analysed frame, in order (online rules)
                        ├─► rule fired ─► PROVISIONAL alert at once
                        ├─► selected frames ─► ② VLM batcher: flush at 5 frames OR 3 s ─► VLM jobs (txn id,
                        │                        semaphore = parallel calls) ─► CONFIRM / DISMISS / escalate
                        │                                                      └─► caption ─┐
                        └─► 1 fps frames + object crops ──────────────────────────────────────┴─► ③ EMBED queue
                                                                   (batches ─► MobileCLIP2 ─► Pinecone upsert)
Stable ids make the two embed sources order-independent: the VLM caption of a frame is upserted under the
same id as the YOLO placeholder caption and simply replaces it.
In-process asyncio queues (one feed). At fleet scale the same stages map onto Kafka/Redis topics.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import Counter, deque
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import cv2
import httpx

import describe
import retrieval  # noqa: F401  (loads .env keys)
from alerts import build_alerts
from missions import MILITARY_BASE
from tracking import TrackParams, _in_zone, _new_tracker, box_color, detect_frame, group, yolo_context

RUNS = Path("output/stream_runs")
TRIGGERS = ("new_person", "loitering", "crowd", "civilian_vehicle")
DONE = object()
UPLOADS_NS = "uploads"          # shared Pinecone namespace for live-feed uploads when dedup=True
FP_MAX_DIST = 10                # dHash bits that may differ and still count as "the same frame"


def dhash(img) -> str:
    """64-bit difference hash of a frame (hex). Same frame -> same/similar hash, even after re-encoding."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def fp_dist(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


# ------------------------------------------------------------------ ① online tracker + rules
class OnlineTracker:
    """run_tracking(), but frame by frame: rules fire the moment their condition becomes true."""

    def __init__(self, p: TrackParams, W: int, H: int):
        from detector import load_model
        self.model, self.tracker, self.p, self.W, self.H = load_model(p.model), _new_tracker(p), p, W, H
        self.gmc = min(1.0, 960 / max(W, 1))
        self.dt = 1.0 / p.analysis_fps
        self.tracks, self.events, self.crowd_on = {}, [], None

    def step(self, img, t: float) -> tuple[list[dict], list[dict], list[dict]]:
        """-> (detections, rule events fired now, VLM triggers fired now)"""
        p = self.p
        boxes, _ = detect_frame(self.model, img, p, floor=min(p.conf, 0.1))
        ids = {}
        if len(boxes):
            small = cv2.resize(img, None, fx=self.gmc, fy=self.gmc) if self.gmc < 1 else img
            for row in self.tracker.update(boxes.scaled(self.gmc), small):
                ids[int(row[7])] = int(row[4])
        dets = []
        for k in range(len(boxes)):
            name, conf = self.model.names[int(boxes.cls[k])], float(boxes.conf[k])
            if name == "others" or conf < p.conf:
                continue
            d = {"id": ids.get(k), "cls": name, "group": group(name), "conf": round(conf, 2),
                 "box": [round(float(v)) for v in boxes.xyxy[k]]}
            if d["group"] == "vehicle":
                d["color"] = box_color(img, d["box"])
            dets.append(d)

        new_ev, trig = [], []
        for d in dets:
            if d["id"] is None:
                continue
            tr = self.tracks.setdefault(d["id"], {"cls": Counter(), "first": t, "last": t, "n": 0,
                                                  "colors": Counter(), "zone_s": 0.0, "fired": set(), "crops": []})
            tr["cls"][d["cls"]] += 1
            tr["last"], tr["n"] = t, tr["n"] + 1
            cls = tr["cls"].most_common(1)[0][0]
            grp = group(cls)
            if tr["n"] == p.min_track_frames and grp == "person" and "new_person" in p.rules:          # confirmed new person
                trig.append({"t": t, "trigger": "new_person", "detail": f"{cls} #{d['id']} appears"})
            if d.get("color") and grp == "vehicle":
                tr["colors"][d["color"]] += 1
                c, votes = tr["colors"].most_common(1)[0]
                if (c in p.bad_colors and votes >= p.min_color_votes and "civ" not in tr["fired"]
                        and "civilian_vehicle" in p.rules):
                    tr["fired"].add("civ")
                    share = int(100 * votes / sum(tr["colors"].values()))
                    new_ev.append({"rule": "civilian_vehicle", "t": t, "track": d["id"], "class": cls,
                                   "detail": f"{c} {cls} #{d['id']} — not a military colour ({share}% of sightings)"})
            if _in_zone(d["box"], p.zone, self.W, self.H):
                tr["zone_s"] += self.dt
                if (grp == "person" and tr["zone_s"] >= p.loiter_s and "loiter" not in tr["fired"]
                        and "loitering" in p.rules):
                    tr["fired"].add("loiter")
                    new_ev.append({"rule": "loitering", "t": t, "track": d["id"], "class": cls,
                                   "detail": f"{cls} #{d['id']} inside the zone for {tr['zone_s']:.0f}s "
                                             f"(limit {p.loiter_s:g}s)"})
        persons = sum(d["group"] == "person" for d in dets)
        if persons >= p.crowd_n and self.crowd_on is None and "crowd" in p.rules:
            self.crowd_on = t
            new_ev.append({"rule": "crowd", "t": t, "track": None, "class": "person",
                           "detail": f"{persons} persons visible (limit {p.crowd_n})"})
        elif persons < p.crowd_n:
            self.crowd_on = None
        self.events += new_ev
        trig += [{"t": e["t"], "trigger": e["rule"], "detail": e["detail"]} for e in new_ev if e["rule"] in TRIGGERS]
        return dets, new_ev, trig

    def track_rows(self) -> list[dict]:
        rows = []
        for tid, tr in self.tracks.items():
            if tr["n"] < self.p.min_track_frames:
                continue
            cls = tr["cls"].most_common(1)[0][0]
            col = tr["colors"].most_common(1)[0] if tr["colors"] else None
            rows.append({"id": tid, "class": cls, "group": group(cls), "first_s": tr["first"], "last_s": tr["last"],
                         "seen_s": round(tr["n"] * self.dt, 1), "frames": tr["n"],
                         "color": col[0] if col else None,
                         "color_share": round(col[1] / sum(tr["colors"].values()), 2) if col else None})
        return sorted(rows, key=lambda r: r["first_s"])


# ------------------------------------------------------------------ helpers
@lru_cache(maxsize=1)
def _embedder():
    from retrieval import embedders
    return embedders.load("mobileclip2_s0")


def _draw(img, dets, width=720):
    s = width / img.shape[1]
    out = cv2.resize(img, (width, int(img.shape[0] * s)))
    for d in dets:
        c = (237, 140, 51) if d["group"] == "person" else (36, 102, 231)
        x0, y0, x1, y1 = (int(v * s) for v in d["box"])
        cv2.rectangle(out, (x0, y0), (x1, y1), c, 2)
        lab = f"{d.get('color', '') + ' ' if d.get('color') else ''}{d['cls']}" + (f" #{d['id']}" if d["id"] else "")
        cv2.putText(out, lab, (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _crop(img, box, pad=0.5, min_side=64):
    from retrieval.corpus import _crop as c
    return c(img, box, pad, min_side)


# ------------------------------------------------------------------ the stream
class Stream:
    """One live feed. start() runs everything in a background thread; the UI reads .state."""

    def __init__(self, video: str | Path, speed: float = 1.0, provider: str = "gemini",
                 vlm_model: str = "gemini-flash-lite-latest", batch_size: int = 5, flush_s: float = 3.0,
                 concurrency: int = 5, heartbeat_s: float = 30.0, mission: str = MILITARY_BASE,
                 embed: bool = True, params: TrackParams = TrackParams(), dedup: bool = False):
        self.video, self.speed, self.p = Path(video), speed, params
        self.provider_name, self.vlm_model = provider, vlm_model
        self.batch_size, self.flush_s, self.concurrency, self.heartbeat_s = batch_size, flush_s, concurrency, heartbeat_s
        self.mission, self.embed_on = mission, embed
        self.run_id = time.strftime("%Y%m%d-%H%M%S") + "_" + self.video.stem[:40]
        self.dir = RUNS / self.run_id
        # dedup=True: one shared namespace; ids = <clip name>|frame|<t>, so re-runs of a clip skip what's indexed
        self.dedup = dedup
        self.clip = self.video.stem[:60] if dedup else self.run_id
        self.namespace = UPLOADS_NS if dedup else "upload-" + self.run_id
        self._seen, self._seen_fp = set(), {}
        self.native_fps = None
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        self.state = {"status": "starting", "t": 0.0, "duration": 0.0, "lag_s": 0.0, "yolo_ms": 0, "frame": None,
                      "n_dets": 0, "events": [], "triggers": [], "selected": [], "results": {}, "alerts": [],
                      "dismissed": [], "vlm": Counter(), "embed": Counter(), "log": deque(maxlen=300),
                      "errors": [], "started": time.time(), "namespace": self.namespace, "run_dir": str(self.dir)}
        self.results, self.thread = [], None

    # ---- public
    def start(self):
        self.thread = threading.Thread(target=lambda: asyncio.run(self._main()), daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.stop_flag.set()

    def _log(self, **e):
        e["wall"] = round(time.time() - self.state["started"], 2)
        self.state["log"].appendleft(e)

    def _recompute_alerts(self, final=False):
        out = build_alerts(sorted(self.results, key=lambda r: r["timestamp_s"]), list(self.state["events"]))
        for a in out["alerts"]:
            if not final and a["status"] in ("unverified", "rule"):
                a["status"] = "provisional"            # waiting for the VLM
        with self.lock:
            self.state["alerts"], self.state["dismissed"] = out["alerts"], out["dismissed"]

    # ---- main
    async def _main(self):
        try:
            await self._run()
        except Exception as e:  # surface in UI
            import traceback
            self.state["errors"].append(f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
            self.state["status"] = "error"

    async def _run(self):
        S = self.state
        for sub in ("frames", "grid", "crops"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        describe.MISSION = self.mission
        provider = describe.get_provider(self.provider_name)
        if self.provider_name == "gemini":
            provider.model = self.vlm_model
        cap = cv2.VideoCapture(str(self.video))
        native = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.native_fps = round(native, 3)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        S["duration"] = total / native
        S["status"] = "loading models"
        trk = await asyncio.to_thread(OnlineTracker, self.p, W, H)
        idx_pc = None
        if self.embed_on:
            from retrieval import pinecone_store as P
            await asyncio.to_thread(_embedder)
            try:
                idx_pc = await asyncio.to_thread(P.index)
            except Exception as e:
                S["errors"].append(f"Pinecone unavailable, embedding locally only: {e}")
            if idx_pc is not None and self.dedup:
                ok, first = cv2.VideoCapture(str(self.video)).read()
                if ok:
                    try:
                        await asyncio.to_thread(self._dedup_init, idx_pc, P, first)
                    except Exception as e:                                   # noqa: BLE001
                        S["errors"].append(f"dedup check failed, embedding everything: {e}")
        vlm_q, emb_q = asyncio.Queue(), asyncio.Queue()
        sem = asyncio.Semaphore(self.concurrency)
        client = httpx.AsyncClient(timeout=60 + 15 * self.batch_size)
        vlm_tasks = []
        batcher = asyncio.create_task(self._vlm_batcher(vlm_q, emb_q, provider, client, sem, vlm_tasks))
        embedder = asyncio.create_task(self._embed_worker(emb_q, idx_pc)) if self.embed_on else None
        start_epoch = time.time()

        step = max(1, round(native / self.p.analysis_fps))
        recent = deque(maxlen=int(3 * self.p.analysis_fps))      # (t, img) ring buffer
        last_sel, next_hb, future, fid, last_grid = -1e9, 0.0, [], 0, -1
        S["status"] = "live"
        S["feed_start"] = time.time()          # wall clock when feed time 0 began (UI player syncs to it)
        S["speed"] = self.speed
        wall0, idx, last_save = time.perf_counter(), 0, 0.0
        while not self.stop_flag.is_set():
            if not cap.grab():
                break
            if idx % step:
                idx += 1
                continue
            ok, img = cap.retrieve()
            if not ok:
                break
            t = idx / native
            idx += 1
            # play at real speed: wait until this frame's moment
            ahead = t / self.speed - (time.perf_counter() - wall0)
            if ahead > 0:
                await asyncio.sleep(ahead)
            c0 = time.perf_counter()
            dets, new_ev, trig = await asyncio.to_thread(trk.step, img, t)
            ms = 1000 * (time.perf_counter() - c0)
            recent.append((t, img))
            with self.lock:
                S["yolo_frames"] = S.get("yolo_frames", 0) + 1
                S.update(t=round(t, 2), yolo_ms=round(ms), n_dets=len(dets),
                         lag_s=round(max(0.0, (time.perf_counter() - wall0) - t / self.speed), 1),
                         frame=_draw(img, dets))
                S["events"] += new_ev
                S["triggers"] += trig
            for e in new_ev:
                self._log(kind="rule", t=round(t, 1), rule=e["rule"], detail=e["detail"])
            if new_ev:
                self._recompute_alerts()                 # provisional alert appears immediately
            if t - last_save >= 10:                      # partial outputs, so the agent can query a running feed
                last_save = t
                with self.lock:
                    self._save(trk)

            # --- pick frames for the VLM (online version of vlm_selection)
            sel = []
            if trig:
                sel.append(("trigger", ",".join(sorted({x["trigger"] for x in trig}))))
                future.append(t + 1.0)                   # +1 s follow-up frame
            elif future and t >= future[0]:
                future.pop(0)
                sel.append(("trigger", "follow-up"))
            if not sel and self.heartbeat_s and t >= next_hb:
                sel.append(("heartbeat", "heartbeat"))
            if t >= next_hb:
                next_hb = (int(t // self.heartbeat_s) + 1) * self.heartbeat_s if self.heartbeat_s else 1e18
            if sel and t - last_sel >= 0.9:
                last_sel = t
                path = self.dir / "frames" / f"frame_{fid:05d}.jpg"
                cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                ctx = yolo_context({"frames": [{"t": t, "dets": dets}], "events": trk.events}, t)
                kf = {"frame_id": fid, "timestamp_s": round(t, 2), "path": str(path).replace("\\", "/"),
                      "reason": sel[0][0], "why": sel[0][1], "yolo": ctx, "dets": dets,
                      "queued_wall": time.time()}
                fid += 1
                with self.lock:
                    S["selected"].append(kf)
                    S["vlm"]["queued"] += 1
                await vlm_q.put(kf)

            # --- YOLO side of the embed queue: 1 fps frames + crops
            if self.embed_on and int(t) != last_grid:
                last_grid = int(t)
                await emb_q.put(self._grid_items(img, t, dets, trk, start_epoch))
        cap.release()

        S["status"] = "finishing (waiting for VLM + embeddings)"
        await vlm_q.put(DONE)
        await batcher
        if vlm_tasks:
            await asyncio.gather(*vlm_tasks)
        await client.aclose()
        if embedder:
            await emb_q.put(DONE)
            await embedder
        self._recompute_alerts(final=True)
        self._save(trk)
        S["status"] = "stopped" if self.stop_flag.is_set() else "finished"

    # ---- ② VLM: batch 5 frames OR flush after flush_s
    async def _vlm_batcher(self, q, emb_q, provider, client, sem, tasks):
        pending, first, txn = [], None, 0
        while True:
            timeout = None if not pending else max(0.0, first + self.flush_s - time.time())
            try:
                kf = await asyncio.wait_for(q.get(), timeout)
            except asyncio.TimeoutError:
                kf = None
            if kf is not DONE and kf is not None:
                pending.append(kf)
                first = first or time.time()
            full, late = len(pending) >= self.batch_size, pending and time.time() - first >= self.flush_s
            if pending and (full or late or kf is DONE):
                txn += 1
                tid = f"vlm-{txn:04d}"
                why = "5 frames" if full else ("timeout" if late else "end of feed")
                self._log(kind="vlm_batch", txn=tid, frames=[k["frame_id"] for k in pending], flush=why)
                tasks.append(asyncio.create_task(self._vlm_job(tid, pending, emb_q, provider, client, sem)))
                pending, first = [], None
            if kf is DONE:
                return

    async def _vlm_job(self, tid, kfs, emb_q, provider, client, sem):
        S = self.state
        S["vlm"]["in_flight"] += 1
        t0 = time.time()
        attempts = []
        out = await describe._describe_batch(provider, client, sem, kfs, on_event=attempts.append)
        S["vlm"]["in_flight"] -= 1
        S["vlm"]["batches"] += 1
        ok = [r for r in out if r.get("description")]
        S["vlm"]["done"] += len(ok)
        S["vlm"]["failed"] += len(out) - len(ok)
        S["vlm"]["tokens"] += sum(a.get("tokens_in", 0) + a.get("tokens_out", 0) for a in attempts)
        tokens = sum(a.get("tokens_in", 0) + a.get("tokens_out", 0) for a in attempts)
        self._log(kind="vlm_done", txn=tid, frames=[k["frame_id"] for k in kfs], ok=len(ok), seconds=round(time.time() - t0, 1),
                  attempts=len(attempts), tokens=tokens,
                  error=next((r["error"] for r in out if r.get("error")), None))
        with self.lock:
            for r in out:
                r["done_wall"] = time.time()
                S["results"][r["frame_id"]] = r
            self.results += ok
        self._recompute_alerts()                         # confirm / dismiss / escalate
        if self.embed_on:
            await emb_q.put([self._vlm_item(r) for r in ok])

    # ---- ③ embedding: two sources (YOLO, VLM) -> one queue -> MobileCLIP2 -> Pinecone
    def _base(self, t, start_epoch=None):
        return {"clip": self.clip, "t": round(t, 2), "t_src": round(t, 2), "negative_clip": False,
                "utc_epoch": round((start_epoch or self.state["started"]) + t, 3), "time_source": "upload"}

    def _grid_items(self, img, t, dets, trk, start_epoch):
        from retrieval.corpus import yolo_tags
        p = self.dir / "grid" / f"grid_{t:06.2f}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        tags = yolo_tags({"frames": [{"t": t, "dets": dets}], "events": trk.events}, t)
        items = [{**self._base(t, start_epoch), "kind": "frame", "path": str(p).replace("\\", "/"), "fp": dhash(img),
                  "vlm_reviewed": False, "selection_reason": ["none"], "vlm_risk": "unreviewed",
                  "caption": tags["yolo_text"], "caption_source": "yolo_template", **tags}]
        for d in dets:                                   # <=3 crops per track, >=3 s apart, confident boxes
            tr = trk.tracks.get(d["id"]) if d["id"] is not None else None
            if not tr or tr["n"] < self.p.min_track_frames or d["conf"] < 0.4 or d["group"] not in ("person", "vehicle"):
                continue
            if len(tr["crops"]) >= 3 or (tr["crops"] and t - tr["crops"][-1] < 3.0):
                continue
            tr["crops"].append(t)
            cp = self.dir / "crops" / f"trk{d['id']:04d}_{t:06.2f}.jpg"
            cv2.imwrite(str(cp), _crop(img, d["box"]), [cv2.IMWRITE_JPEG_QUALITY, 92])
            col = tr["colors"].most_common(1)[0][0] if tr["colors"] else ""
            items.append({**self._base(t, start_epoch), "kind": "crop", "path": str(cp).replace("\\", "/"),
                          "track_id": str(d["id"]), "cls": tr["cls"].most_common(1)[0][0], "group": d["group"],
                          "color": col, "det_color": d.get("color") or "", "conf": d["conf"],
                          "box": d["box"]})
        return items

    def _vlm_item(self, r):
        from retrieval.corpus import caption_from, yolo_tags
        d = r["description"]
        tags = yolo_tags({"frames": [{"t": r["timestamp_s"], "dets": r.get("dets", [])}],
                          "events": list(self.state["events"])}, r["timestamp_s"])
        img = cv2.imread(r["path"])
        return {**self._base(r["timestamp_s"]), "kind": "frame", "path": r["path"], "vlm_reviewed": True,
                "fp": dhash(img) if img is not None else None,
                "selection_reason": [r.get("why", r.get("reason", ""))], "vlm_risk": d.get("risk_hint", "none"),
                "caption": caption_from(d), "caption_source": "vlm", **tags}

    async def _embed_worker(self, q, idx_pc):
        from retrieval import pinecone_store as P
        from retrieval.corpus import stable_id
        S, txn, done = self.state, 0, False
        while not done:
            items = []
            first = await q.get()
            if first is DONE:
                break
            items += first
            t_end = time.time() + 1.0                   # gather up to ~1 s / 48 items per embed batch
            while len(items) < 48 and time.time() < t_end:
                try:
                    nxt = await asyncio.wait_for(q.get(), max(0.0, t_end - time.time()))
                except asyncio.TimeoutError:
                    break
                if nxt is DONE:
                    done = True
                    break
                items += nxt
            txn += 1
            tid = f"emb-{txn:04d}"
            for it in items:
                it["id"] = stable_id(it)
            S["embed"]["queued"] += len(items)
            t0 = time.time()
            try:
                n = await asyncio.to_thread(self._embed_upsert, items, idx_pc, P)
                S["embed"]["vectors"] += n
                S["embed"]["batches"] += 1
                self._log(kind="embed", txn=tid, items=len(items), vectors=n, seconds=round(time.time() - t0, 1),
                          sources=dict(Counter("vlm" if it.get("caption_source") == "vlm" else "yolo" for it in items)))
            except Exception as e:
                S["errors"].append(f"{tid}: {type(e).__name__}: {e}")

    def _dedup_init(self, idx, P, first_img):
        """Decide the clip name and load what Pinecone already has for it.
        Same name + same first frame -> same clip (skip what is indexed). Same name but a different video ->
        a new name <stem>~<fp>, so the old clip is never overwritten."""
        fp0, base = dhash(first_img), self.video.stem[:60]
        for name in (base, f"{base}~{fp0[:8]}"):
            ids = P.existing_ids(idx, name + "|", self.namespace)
            frame_img = sorted(i for i in ids if "|frame|" in i and i.endswith("#img"))
            if not frame_img:                                    # nothing indexed under this name -> new clip
                self.clip = name
                break
            meta = P.fetch_meta(idx, frame_img[:1], self.namespace)  # earliest frame (ids sort by time)
            old_fp = next(iter(meta.values()), {}).get("fp")
            if old_fp and fp_dist(old_fp, fp0) <= FP_MAX_DIST:  # same video -> reuse
                self.clip = name
                self._seen = ids
                self._seen_fp = {k: v.get("fp") for k, v in P.fetch_meta(idx, frame_img, self.namespace).items()}
                break
        else:
            self.clip = f"{base}~{fp0[:8]}"
        n_img = sum(i.endswith("#img") for i in self._seen)
        self._log(kind="dedup", clip=self.clip, already_indexed=n_img,
                  detail=f"{n_img} image vectors of '{self.clip}' already in Pinecone -> skipped when seen again"
                  if n_img else f"new clip '{self.clip}' -> embedding everything")

    def _already(self, it) -> bool:
        """Image of this item is already in Pinecone (and, for 1 fps frames, it is really the same picture)."""
        vid = it["id"] + "#img"
        if vid not in self._seen:
            return False
        old = self._seen_fp.get(vid)
        return not (it.get("fp") and old) or fp_dist(it["fp"], old) <= FP_MAX_DIST

    def _embed_upsert(self, items, idx_pc, P):
        m = _embedder()
        by_id = {it["id"]: it for it in items}
        frames = [it for it in items if it["kind"] == "frame"]
        crops = [it for it in items if it["kind"] == "crop"]
        new_f = [f for f in frames if not self._already(f)]
        new_c = [c for c in crops if not self._already(c)]
        caps = [f for f in frames if f.get("caption") and (f.get("caption_source") == "vlm" or f in new_f)]
        skipped = (len(frames) - len(new_f)) + (len(crops) - len(new_c))
        if skipped:
            with self.lock:
                self.state["embed"]["skipped"] += skipped
        n = 0
        jobs = [("frame_img", new_f, lambda xs: m.embed_images([x["path"] for x in xs])),
                ("crop_img", new_c, lambda xs: m.embed_images([x["path"] for x in xs])),
                ("caption", caps, lambda xs: m.embed_texts([x["caption"] for x in xs]))]
        for unit, xs, fn in jobs:
            if not xs:
                continue
            v = fn(xs)
            if idx_pc is not None:
                n += P.upsert_unit(idx_pc, by_id, [x["id"] for x in xs], v, unit, self.namespace)
            else:
                n += len(xs)
        with open(self.dir / "items.jsonl", "a") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        return n

    # ---- outputs (same file names as the batch pipeline, so other pages / the agent can read them)
    def _save(self, trk):
        S = self.state
        (self.dir / "tracking.json").write_text(json.dumps(
            {"params": asdict(self.p), "tracks": trk.track_rows(), "events": trk.events, "streamed": True,
             "selection": {"triggers": S["triggers"], "selected": [{k: v for k, v in s.items() if k != "dets"}
                                                                    for s in S["selected"]]}}, indent=1))
        with open(self.dir / "descriptions.jsonl", "w") as f:
            for r in sorted(S["results"].values(), key=lambda r: r["frame_id"]):
                f.write(json.dumps(r) + "\n")
        (self.dir / "alerts.json").write_text(json.dumps(
            {"alerts": S["alerts"], "dismissed": S["dismissed"]}, indent=1))
        (self.dir / "stream_log.json").write_text(json.dumps(
            {"vlm": dict(S["vlm"]), "embed": dict(S["embed"]), "log": list(S["log"]), "errors": S["errors"],
             "namespace": self.namespace, "clip": self.clip, "video": str(self.video), "speed": self.speed,
             "duration_s": round(S["duration"], 2), "native_fps": self.native_fps,
             "analysis_fps": self.p.analysis_fps, "yolo_frames": S.get("yolo_frames", 0)},
            indent=1, default=str))
