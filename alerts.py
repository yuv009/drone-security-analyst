"""Stage 3 of the final pipeline: raise alerts AFTER the VLM has looked.

YOLO + tracker (stage 1) proposes moments, the VLM (stage 2) describes them, and here both are
combined into alerts:
  - VLM says medium/high risk                    -> alert (source "vlm")
  - tracker rule (loitering / crowd / zone) fired -> checked against the VLM frame(s) near it:
        VLM risk medium/high -> "confirmed" alert, severity raised one step
        VLM risk low         -> "watch" (low severity)
        VLM risk none        -> "dismissed" (kept in the log, not alerted) = fewer false alarms
        no VLM frame nearby  -> "unverified" (low severity)
  - alerts of the same kind within `cooldown_s` are merged (no alert storms).
"""
from __future__ import annotations

SEV = ["none", "low", "medium", "high"]
ACTION = {"high": "Notify guard now; send drone closer / hover and record.",
          "medium": "Send drone closer for a second look.",
          "low": "Keep watching on the next patrol pass."}


def _nearest(results, t, window_s):
    near = [r for r in results if r.get("description") and abs(r["timestamp_s"] - t) <= window_s]
    return max(near, key=lambda r: SEV.index(r["description"].get("risk_hint", "none")), default=None)


def build_alerts(results: list[dict], rule_events: list[dict], window_s: float = 2.0,
                 cooldown_s: float = 10.0, rules=("loitering", "crowd", "civilian_vehicle")) -> dict:
    raw, dismissed = [], []
    for r in results:                                       # VLM-only alerts
        d = r.get("description") or {}
        risk = d.get("risk_hint", "none")
        if risk in ("medium", "high"):
            raw.append({"t": r["timestamp_s"], "kind": "vlm_risk", "severity": risk, "status": "vlm",
                        "frame_id": r["frame_id"], "detail": d.get("security_notes") or d.get("scene", "")})
    for e in rule_events:                                   # tracker rules, verified by the VLM
        if e["rule"] not in rules:
            continue
        r = _nearest(results, e["t"], window_s)
        risk = r["description"].get("risk_hint", "none") if r else None
        base = {"t": e["t"], "kind": e["rule"], "frame_id": r["frame_id"] if r else None,
                "detail": e["detail"] + (f" — VLM: {r['description'].get('security_notes') or r['description'].get('scene', '')}"
                                         if r else "")}
        if e["rule"] == "civilian_vehicle":                # mission rule: civilian vehicle on base = medium floor
            if risk in ("medium", "high"):
                raw.append(base | {"severity": "high", "status": "confirmed"})
            else:
                raw.append(base | {"severity": "medium", "status": "rule" if r else "unverified"})
            continue
        if risk is None:
            raw.append(base | {"severity": "low", "status": "unverified"})
        elif risk in ("medium", "high"):
            raw.append(base | {"severity": SEV[min(3, SEV.index(risk) + 1)], "status": "confirmed"})
        elif risk == "low":
            raw.append(base | {"severity": "low", "status": "watch"})
        else:
            dismissed.append(base | {"severity": "none", "status": "dismissed"})

    raw.sort(key=lambda a: a["t"])
    alerts = []
    for a in raw:                                           # cooldown merge per kind
        prev = next((x for x in reversed(alerts) if x["kind"] == a["kind"]), None)
        if prev and a["t"] - prev["last_t"] <= cooldown_s:
            prev["last_t"] = a["t"]
            prev["count"] += 1
            if SEV.index(a["severity"]) > SEV.index(prev["severity"]):
                prev.update(severity=a["severity"], detail=a["detail"], status=a["status"])
            continue
        alerts.append(a | {"last_t": a["t"], "count": 1})
    for a in alerts:
        a["action"] = ACTION.get(a["severity"], "")
    return {"alerts": alerts, "dismissed": dismissed,
            "stats": {"alerts": len(alerts),
                      "alerts_high": sum(a["severity"] == "high" for a in alerts),
                      "alerts_medium": sum(a["severity"] == "medium" for a in alerts),
                      "alerts_low": sum(a["severity"] == "low" for a in alerts),
                      "rule_events_dismissed_by_vlm": len(dismissed),
                      "rule_events_confirmed_by_vlm": sum(a["status"] == "confirmed" for a in raw)}}
