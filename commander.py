"""Commander: one LLM call before the feed starts.

Plain-text mission  ->  mission profile JSON  ->  validated  ->  TrackParams (YOLO rules) + VLM mission prompt.
The LLM may only pick from the menu below (existing rules, clamped ranges); it cannot invent rules.
Configure once: the profile is fixed for the whole run.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace

import httpx

from describe import parse_json
from tracking import COLORS, TrackParams

RULES = {
    "new_person": "a person appears (confirmed track) -> frame sent to the VLM",
    "loitering": "a person stays inside the zone for >= loiter_s seconds",
    "crowd": "crowd_n or more people visible at once",
    "civilian_vehicle": "a vehicle whose colour is in bad_colors",
}
YOLO_CLASSES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
                "awning-tricycle", "bus", "motor"]
RANGES = {"loiter_s": (3.0, 300.0), "crowd_n": (2, 100), "heartbeat_s": (5.0, 120.0)}
ZONES = {"center": (0.25, 0.25, 0.75, 0.75), "wide": (0.1, 0.1, 0.9, 0.9), "full": (0.0, 0.0, 1.0, 1.0)}

PROMPT = """You configure a security drone's perception system for one patrol mission.

THE SYSTEM CAN ONLY DO THIS:
- Detector (YOLO, aerial): classes {classes}. It CANNOT detect fire, smoke, animals, weapons, boats, objects.
- Vehicle colour estimate per track, one of: {colors}.
- Rules you can switch on/off and tune:
{rules}
- Zone of interest (fraction of frame): one of {zones}.
- heartbeat_s: the VLM also looks at one frame every N seconds even if no rule fired ({hb_lo:g}-{hb_hi:g}).
  Use a SHORT heartbeat when the mission cares about things YOLO cannot detect.
- A vision-language model (VLM) reviews the selected frames using a mission prompt you write.

DEFAULTS (tested; keep them unless the mission clearly asks for something else):
  loiter_s {d_lo:g}, crowd_n {d_cr} (normal walking groups must NOT trigger it), heartbeat_s 30, zone center.

MISSION FROM THE USER:
{mission}

Return ONLY JSON:
{{"summary": "<one sentence: what this patrol watches for>",
 "rules": {{"new_person": true|false, "loitering": true|false, "crowd": true|false, "civilian_vehicle": true|false}},
 "loiter_s": <number {lo_lo:g}-{lo_hi:g}>,
 "crowd_n": <int {cr_lo}-{cr_hi}>,
 "bad_colors": [<colours that should raise civilian_vehicle; [] if the rule is off>],
 "zone": "<one of {zones}>",
 "heartbeat_s": <number>,
 "vlm_prompt": "<3-6 sentences for the VLM: the site, what is normal, what is suspicious, what is low/medium/high risk>",
 "not_detectable": [<ONLY things this mission explicitly mentions or clearly implies that YOLO cannot detect; [] if none>],
 "reasoning": "<2-3 short lines: why these settings>"}}"""


def build_prompt(mission: str) -> str:
    return PROMPT.format(
        classes=", ".join(YOLO_CLASSES), colors=", ".join(COLORS),
        rules="\n".join(f"  * {k}: {v}" for k, v in RULES.items()), zones=", ".join(ZONES),
        hb_lo=RANGES["heartbeat_s"][0], hb_hi=RANGES["heartbeat_s"][1],
        lo_lo=RANGES["loiter_s"][0], lo_hi=RANGES["loiter_s"][1],
        cr_lo=RANGES["crowd_n"][0], cr_hi=RANGES["crowd_n"][1], d_lo=TrackParams().loiter_s,
        d_cr=TrackParams().crowd_n, mission=mission.strip())


def _clamp(v, key, cast, default):
    lo, hi = RANGES[key]
    try:
        return cast(min(hi, max(lo, cast(v))))
    except (TypeError, ValueError):
        return default


def validate(raw: dict, mission: str = "") -> tuple[dict, list[str]]:
    """LLM output -> clean profile + list of fixes made (shown to the user)."""
    fixes, d = [], TrackParams()
    raw = raw if isinstance(raw, dict) else {}
    rules_in = raw.get("rules") if isinstance(raw.get("rules"), dict) else {}
    rules = {k: bool(rules_in.get(k, True)) for k in RULES}
    for k in set(rules_in) - set(RULES):
        fixes.append(f"dropped unknown rule '{k}'")
    colors = [c for c in (raw.get("bad_colors") or []) if c in COLORS]
    if set(raw.get("bad_colors") or []) - set(colors):
        fixes.append(f"dropped unknown colours {sorted(set(raw['bad_colors']) - set(colors))}")
    if rules["civilian_vehicle"] and not colors:
        rules["civilian_vehicle"] = False
        fixes.append("civilian_vehicle switched off (no colours given)")
    zone = raw.get("zone") if raw.get("zone") in ZONES else "center"
    if raw.get("zone") not in ZONES:
        fixes.append(f"zone '{raw.get('zone')}' unknown -> center")
    prof = {
        "summary": str(raw.get("summary") or "").strip(),
        "rules": rules,
        "loiter_s": _clamp(raw.get("loiter_s"), "loiter_s", float, d.loiter_s),
        "crowd_n": _clamp(raw.get("crowd_n"), "crowd_n", int, d.crowd_n),
        "bad_colors": colors,
        "zone": zone,
        "heartbeat_s": _clamp(raw.get("heartbeat_s"), "heartbeat_s", float, 30.0),
        "vlm_prompt": str(raw.get("vlm_prompt") or "").strip() or mission.strip(),
        "not_detectable": [str(x) for x in (raw.get("not_detectable") or [])][:10],
        "reasoning": str(raw.get("reasoning") or "").strip(),
        "mission": mission.strip(),
    }
    for k in ("loiter_s", "crowd_n", "heartbeat_s"):
        if raw.get(k) is not None and prof[k] != raw.get(k):
            fixes.append(f"{k} {raw.get(k)} -> {prof[k]} (allowed {RANGES[k][0]}-{RANGES[k][1]})")
    return prof, fixes


def to_params(prof: dict, base: TrackParams | None = None) -> TrackParams:
    """Profile -> TrackParams (YOLO side). Disabled rules are not in .rules."""
    return replace(base or TrackParams(), loiter_s=prof["loiter_s"], crowd_n=prof["crowd_n"],
                   bad_colors=tuple(prof["bad_colors"]), zone=ZONES[prof["zone"]],
                   rules=tuple(k for k, on in prof["rules"].items() if on))


def vlm_mission(prof: dict) -> str:
    """Profile -> mission text for the VLM prompt (describe.MISSION)."""
    s = prof["vlm_prompt"]
    if prof["not_detectable"]:
        s += ("\nThe object detector CANNOT see: " + ", ".join(prof["not_detectable"])
              + ". You are the only check for these - look for them in every frame and raise risk if present.")
    return s


def configure(mission: str, model: str = "gemini-flash-lite-latest", timeout: float = 60) -> tuple[dict, list[str]]:
    """One Gemini call -> (validated profile, fixes)."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"role": "user", "parts": [{"text": build_prompt(mission)}]}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}
    for attempt in range(4):                      # key in a header, so it never appears in error messages
        r = httpx.post(url, headers={"x-goog-api-key": key}, json=body, timeout=timeout)
        if r.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
            break
        time.sleep(2 * (attempt + 1))
    if r.status_code != 200:
        raise RuntimeError(f"Gemini {r.status_code}: {r.text[:200]}")
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    return validate(parse_json(text), mission)


if __name__ == "__main__":
    import sys
    import retrieval  # noqa: F401  (loads .env)
    prof, fixes = configure(" ".join(sys.argv[1:]))
    print(json.dumps(prof, indent=2))
    print("fixes:", fixes)
