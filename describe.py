"""Step 1b: keyframes -> security-oriented JSON descriptions.

Frames are sent to a vision model concurrently (asyncio), with a semaphore
capping how many calls run at once so we stay inside free-tier rate limits.
Results come back out of order, so they are sorted by frame_id at the end.

Providers are swappable: "gemini", "groq", or "mock" (offline, for tests).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import re
import time
from pathlib import Path

import httpx

PROMPT = """You are the vision module of a drone security system watching a private property.
You receive {n} frame(s) from the same camera, in time order. Each image is preceded by its label
"Frame <id> (t=<seconds>s)". Use the earlier frames as context (e.g. the same person moving
between frames), but describe each frame separately and ONLY what is visible in it.
Do not guess identities.
A label may also say what an automatic object detector saw (counts, rules that fired). Treat it as a
hint that can be wrong: confirm or correct it from the image, and judge whether it is a real
security concern (e.g. a "crowd" at a bus stop is normal; a person at a fence at night is not).

Return JSON with exactly this shape, one entry per frame, in the same order:
{{"frames": [
  {{"frame_id": <id from the label>,
    "scene": "short description of the area (e.g. 'main gate, night, lit by floodlight')",
    "objects": [
      {{"type": "person|vehicle|animal|bag|other",
        "attributes": "colour, size, clothing, make/model if clearly visible",
        "action": "what it is doing (walking, parked, entering, standing still...)",
        "location": "where in the scene (near gate, on driveway, by fence...)"}}
    ],
    "security_notes": "anything relevant to security: face covered, carrying tools, gate open, climbing, running, unusual hour cues. Empty string if nothing.",
    "risk_hint": "none|low|medium|high"}}
]}}
If nothing notable is present in a frame, give it an empty objects list."""


MISSION = ""          # site / mission context, set per run by the pipeline (e.g. "military base…")


def prompt_text(n: int) -> str:
    base = PROMPT.format(n=n)
    if MISSION.strip():
        base = f"MISSION CONTEXT (judge risk against this):\n{MISSION.strip()}\n\n" + base
    return base


def frame_label(kf: dict) -> str:
    lab = f"Frame {kf['frame_id']} (t={kf['timestamp_s']:.1f}s)"
    if kf.get("yolo"):                                   # stage-1 detector context (hint, may be wrong)
        lab += f" — object detector saw: {kf['yolo']}"
    return lab


# ---------------------------------------------------------------- providers
# Every provider takes a BATCH of frames (list of (keyframe dict, jpeg bytes)) and makes ONE
# API call for all of them; the call counts as one request against the rate limit.
class Provider:
    name = "base"
    max_images = 16                                      # per request

    model = "?"

    async def describe(self, client: httpx.AsyncClient, batch: list[tuple[dict, bytes]]) -> tuple[str, dict]:
        """Returns (model text, {"tokens_in", "tokens_out"})."""
        raise NotImplementedError


class GeminiProvider(Provider):
    name = "gemini"
    max_images = 16

    def __init__(self, model: str | None = None):
        self.key = os.environ["GEMINI_API_KEY"]
        # check AI Studio for current model names; override with GEMINI_MODEL
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-flash-latest")

    async def describe(self, client, batch):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        parts = [{"text": prompt_text(len(batch))}]
        for kf, img in batch:                            # label, then the image it names
            parts.append({"text": frame_label(kf)})
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(img).decode()}})
        body = {"contents": [{"parts": parts}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2}}
        r = await client.post(url, json=body, headers={"x-goog-api-key": self.key})
        r.raise_for_status()
        j = r.json()
        u = j.get("usageMetadata", {})
        return (j["candidates"][0]["content"]["parts"][0]["text"],
                {"tokens_in": u.get("promptTokenCount", 0), "tokens_out": u.get("candidatesTokenCount", 0)})


class GroqProvider(Provider):
    """Groq's OpenAI-compatible endpoint. Check console.groq.com for current vision models."""
    name = "groq"
    max_images = 5                                       # Groq vision models cap images per request

    def __init__(self, model: str | None = None):
        self.key = os.environ["GROQ_API_KEY"]
        self.model = model or os.environ.get("GROQ_MODEL", "qwen/qwen3.6-27b")

    async def describe(self, client, batch):
        content = [{"type": "text", "text": prompt_text(len(batch))}]
        for kf, img in batch:
            content.append({"type": "text", "text": frame_label(kf)})
            content.append({"type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(img).decode()}})
        body = {"model": self.model, "temperature": 0.2,
                "messages": [{"role": "user", "content": content}]}
        r = await client.post("https://api.groq.com/openai/v1/chat/completions",
                              json=body, headers={"Authorization": f"Bearer {self.key}"})
        r.raise_for_status()
        j = r.json()
        u = j.get("usage", {})
        return (j["choices"][0]["message"]["content"],
                {"tokens_in": u.get("prompt_tokens", 0), "tokens_out": u.get("completion_tokens", 0)})


class MockProvider(Provider):
    """No network. Returns plausible fake output so the pipeline can be tested offline."""
    name = "mock"
    model = "mock"

    async def describe(self, client, batch):
        await asyncio.sleep(random.uniform(0.05, 0.3))   # random latency -> out-of-order completion
        text = json.dumps({"frames": [
            {"frame_id": kf["frame_id"], "scene": f"mock scene ({len(batch)} frames/request)",
             "objects": [], "security_notes": "", "risk_hint": "none"} for kf, _ in batch]})
        return text, {"tokens_in": 0, "tokens_out": 0}


def list_gemini_models(key: str) -> list[str]:
    """Model ids this key can call with generateContent (names change often; don't hard-code)."""
    r = httpx.get("https://generativelanguage.googleapis.com/v1beta/models",
                  params={"pageSize": 1000}, headers={"x-goog-api-key": key}, timeout=20)
    r.raise_for_status()
    return sorted(m["name"].removeprefix("models/") for m in r.json().get("models", [])
                  if "generateContent" in m.get("supportedGenerationMethods", [])
                  and "gemini" in m["name"])


def get_provider(name: str) -> Provider:
    return {"gemini": GeminiProvider, "groq": GroqProvider, "mock": MockProvider}[name]()


# ---------------------------------------------------------------- parsing
def parse_json(text: str):
    """Models sometimes wrap JSON in ```json fences or add chatter; be forgiving."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\{\[].*[\}\]]", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def split_batch(data, kfs: list[dict]) -> dict[int, dict]:
    """Map the model's answer back to frame_ids. Falls back to position if ids are missing/wrong."""
    entries = data.get("frames", []) if isinstance(data, dict) else data
    if isinstance(data, dict) and not entries and len(kfs) == 1 and "scene" in data:
        entries = [data]                                 # model answered single-frame style
    by_id = {}
    for e in entries:
        try:
            by_id[int(e.get("frame_id"))] = e
        except (TypeError, ValueError):
            pass
    wanted = [kf["frame_id"] for kf in kfs]
    if not set(wanted) & set(by_id) and len(entries) == len(kfs):
        by_id = dict(zip(wanted, entries))
    return by_id


# ---------------------------------------------------------------- pipeline
async def _describe_batch(provider, client, sem, kfs: list[dict], retries: int = 5,
                          on_event=None) -> list[dict]:
    """One API request for a batch of frames, with retry + backoff. Every attempt is reported to
    on_event(dict) so the experiment log can show latency, status codes, retries and tokens."""
    log = on_event or (lambda e: None)
    ids = [kf["frame_id"] for kf in kfs]
    batch = [(kf, Path(kf["path"]).read_bytes()) for kf in kfs]
    fail = lambda msg: [{**kf, "description": None, "error": msg, "batch_size": len(kfs)} for kf in kfs]
    delay = 2.0
    for attempt in range(1, retries + 1):
        async with sem:
            t = time.perf_counter()
            base = {"kind": "request", "frame_ids": ids, "attempt": attempt,
                    "image_kb": round(sum(len(b) for _, b in batch) / 1024, 1)}
            try:
                raw, usage = await provider.describe(client, batch)
                by_id = split_batch(parse_json(raw), kfs)
                out = []
                for kf in kfs:
                    d = by_id.get(kf["frame_id"])
                    if d:
                        d = {k: v for k, v in d.items() if k != "frame_id"}
                    out.append({**kf, "description": d, "batch_size": len(kfs),
                                "error": None if d else "frame missing from batch response"})
                log({**base, "status": "ok", "latency_s": round(time.perf_counter() - t, 2), **usage,
                     "missing": [kf["frame_id"] for kf, o in zip(kfs, out) if o["error"]]})
                return out
            except httpx.HTTPStatusError as e:
                code = e.response.status_code
                log({**base, "status": f"http_{code}", "latency_s": round(time.perf_counter() - t, 2),
                     "detail": e.response.text[:300]})
                if code not in (429, 500, 502, 503) or attempt == retries:
                    return fail(f"HTTP {code}: {e.response.text[:200]}")
            except (json.JSONDecodeError, KeyError, AttributeError, httpx.TransportError) as e:
                log({**base, "status": type(e).__name__, "latency_s": round(time.perf_counter() - t, 2),
                     "detail": str(e)[:300]})
                if attempt == retries:
                    return fail(f"{type(e).__name__}: {e}")
        await asyncio.sleep(delay + random.random())       # back off outside the semaphore
        delay *= 2
    return fail("retries exhausted")


async def describe_keyframes(keyframes: list[dict], provider: Provider,
                             concurrency: int = 4, out_path: str | Path | None = None,
                             on_result=None, batch_size: int = 1, on_event=None) -> list[dict]:
    """batch_size frames go into each API request (capped by the provider's max_images)."""
    batch_size = max(1, min(batch_size, provider.max_images))
    batches = [keyframes[i:i + batch_size] for i in range(0, len(keyframes), batch_size)]
    sem = asyncio.Semaphore(concurrency)
    results = []
    async with httpx.AsyncClient(timeout=60 + 15 * batch_size) as client:
        tasks = [_describe_batch(provider, client, sem, b, on_event=on_event) for b in batches]
        for coro in asyncio.as_completed(tasks):           # batches finish out of order...
            for res in await coro:
                results.append(res)
                if on_result:
                    on_result(res, len(results), len(keyframes))
    results.sort(key=lambda r: r["frame_id"])              # ...so restore timeline order
    if out_path:
        with open(out_path, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
    return results
