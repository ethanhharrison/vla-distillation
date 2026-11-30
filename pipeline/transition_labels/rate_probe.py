"""One bounded rate experiment on spare Flex capacity; measure completions, not starts."""

import json

from .common import save


STAGES = (900, 1200, 900, 1400, 1200, 900, 1400)


def choose(rows):
    stats = {}
    for rate in sorted(set(STAGES)):
        group = [r for r in rows if r["limit"] == rate]
        seconds = sum(r["seconds"] for r in group)
        good = sum(r["valid"] for r in group)
        errors = sum(r["errors"] for r in group)
        stats[rate] = {
            "success_per_min": 60 * good / max(1, seconds),
            "accepted_fraction": good / max(1, good + errors),
            "windows": len(group),
        }
    best = 900
    for rate in (1200, 1400):
        s = stats[rate]
        if (
            s["windows"] >= 2
            and s["accepted_fraction"] >= 0.20
            and s["success_per_min"] > 1.12 * stats[900]["success_per_min"]
            and s["success_per_min"] > 1.05 * stats[best]["success_per_min"]
        ):
            best = rate
    return {"selected": best, "stats": stats, "windows": rows}


class Probe:
    def __init__(self, root):
        self.flag = root / "ALLOW_RATE_PROBE"
        self.path = root / "rate-experiment.json"
        self.progress = root / "rate-experiment-windows.json"
        self.decision = (
            json.loads(self.path.read_text()) if self.path.exists() else None
        )
        self.rows = (
            json.loads(self.progress.read_text()) if self.progress.exists() else []
        )
        self.started = None
        self.base = None

    def target(self, now, good, errors, healthy):
        if not self.flag.exists():
            self.started = self.base = None
            return 900
        if self.decision:
            return self.decision["selected"]
        if len(self.rows) == len(STAGES):
            self.decision = choose(self.rows)
            save(self.path, self.decision)
            return self.decision["selected"]
        level = STAGES[len(self.rows)]
        if self.started is None:
            if healthy:
                self.started = now
            return level
        # Once a window starts, periods of congestion count. Never exclude the
        # bad parts of a window just because the safety controller backed off.
        if now - self.started >= 45 and self.base is None:
            self.base = (now, good, errors)
        if now - self.started >= 240 and self.base and now - self.base[0] >= 180:
            t, ok, err = self.base
            self.rows.append(
                dict(
                    limit=level,
                    at=t,
                    seconds=now - t,
                    valid=good - ok,
                    errors=errors - err,
                )
            )
            save(self.progress, self.rows)
            self.started = self.base = None
        return level
