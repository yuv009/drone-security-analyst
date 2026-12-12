"""Demo timeline: the footage is from Sep 2008, so whole days are shifted at QUERY time so the newest
recorded day shows as "yesterday" (computed from today's date, never stale). Real KLV UTC is what is stored;
times of day stay real. Site time = US Eastern daylight time (the VIRAT site is in Virginia, September).
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

SITE_TZ = timezone(timedelta(hours=-4), "site")


class Timeline:
    def __init__(self, utc_epochs: list[float], today: date | None = None):
        days = sorted({datetime.fromtimestamp(u, SITE_TZ).date() for u in utc_epochs})
        self.real_days = days
        self.today = today or datetime.now(SITE_TZ).date()
        self.offset_days = (self.today - days[-1]).days - 1 if days else 0
        self.shift = self.offset_days * 86400

    def show(self, utc: float) -> datetime:
        """Real UTC epoch -> datetime on the demo timeline (site time)."""
        return datetime.fromtimestamp(utc + self.shift, SITE_TZ)

    def fmt(self, utc: float | None) -> str:
        return self.show(utc).strftime("%a %d %b %Y %H:%M:%S") if utc else "unknown time"

    def to_real(self, s: str | None) -> float | None:
        """'YYYY-MM-DD[THH:MM[:SS]]' on the demo timeline (site time) -> real UTC epoch."""
        if not s:
            return None
        d = datetime.fromisoformat(s.strip().replace(" ", "T"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=SITE_TZ)
        return d.timestamp() - self.shift

    # --- display time = what the user sees (demo footage shifted, live uploads unshifted)
    @staticmethod
    def parse(s: str | None) -> float | None:
        """'YYYY-MM-DD[THH:MM[:SS]]' (site time) -> display epoch (no shift)."""
        if not s:
            return None
        d = datetime.fromisoformat(s.strip().replace(" ", "T"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=SITE_TZ)
        return d.timestamp()

    @staticmethod
    def fmt_disp(e: float | None) -> str:
        return datetime.fromtimestamp(e, SITE_TZ).strftime("%a %d %b %Y %H:%M:%S") if e else "unknown time"

    def describe(self) -> str:
        lines = [f"Today is {self.today:%A %d %B %Y} (site time)."]
        for d in self.real_days:
            shown = d + timedelta(days=self.offset_days)
            ago = (self.today - shown).days
            rel = "yesterday" if ago == 1 else f"{ago} days ago"
            lines.append(f"Footage exists for {shown:%A %d %B %Y} ({rel}).")
        return " ".join(lines)
