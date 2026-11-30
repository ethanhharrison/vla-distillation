"""One bounded rate experiment on spare Flex capacity; measure completions, not starts."""

import json

from .common import save


STAGES = (900, 1200, 900, 1400, 1200, 900, 1400)
SHAPES = (0, 1, 1, 0, 1, 0)


def summarize(rows, stages):
    stats = {}
    for rate in sorted(set(stages)):
        group = [r for r in rows if r["limit"] == rate]
        seconds = sum(r["seconds"] for r in group)
        good = sum(r["valid"] for r in group)
        errors = sum(r["errors"] for r in group)
        stats[rate] = {
            "success_per_min": 60 * good / max(1, seconds),
            "accepted_fraction": good / max(1, good + errors),
            "windows": len(group),
        }
    return stats


def choose(rows):
    stats = summarize(rows, STAGES)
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


def choose_shape(rows):
    stats = summarize(rows, SHAPES)
    plain, smooth = stats[0], stats[1]
    better = (
        min(plain["windows"], smooth["windows"]) >= 3
        and smooth["success_per_min"] > 1.05 * plain["success_per_min"]
        and smooth["accepted_fraction"] >= 0.94 * plain["accepted_fraction"]
    )
    return {"selected": int(better), "stats": stats, "windows": rows}


class Probe:
    def __init__(self, root, *, shaping=False):
        name = "dispatch-shape-shared" if shaping else "rate-experiment"
        self.flag = root / (
            "ALLOW_SHARED_SHAPE_PROBE" if shaping else "ALLOW_RATE_PROBE"
        )
        self.stages = SHAPES if shaping else STAGES
        self.pick = choose_shape if shaping else choose
        self.path = root / (name + ".json")
        self.progress = root / (name + "-windows.json")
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
            return self.stages[0]
        if self.decision:
            return self.decision["selected"]
        if len(self.rows) == len(self.stages):
            self.decision = self.pick(self.rows)
            save(self.path, self.decision)
            return self.decision["selected"]
        level = self.stages[len(self.rows)]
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


class Pacer:
    """Optionally distribute starts over the minute; never grants wire admission."""

    def __init__(self):
        self.last = None
        self.tokens = 0.0

    def allowance(self, monotonic, rpm, shape, free_workers):
        last, self.last = self.last, monotonic
        if not shape:
            self.tokens = 0.0
            return free_workers
        rate = rpm / 60.0
        elapsed = max(0.0, monotonic - last) if last is not None else 0.0
        self.tokens = min(max(1, rate * 0.45), self.tokens + elapsed * rate)
        return min(free_workers, int(self.tokens))

    def used(self, count, shape):
        if shape:
            if count > self.tokens:
                raise ValueError("Dispatch exceeded pacer allowance")
            self.tokens -= count
