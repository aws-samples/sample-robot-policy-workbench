"""Aggregate episode verdicts into run metrics (success rate with a Wilson score interval)."""
from __future__ import annotations

import math
import statistics


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _num(x):
    """DynamoDB hands numbers back as Decimal: float() them before arithmetic with floats."""
    return None if x is None else float(x)


def items_stats(scored: list[dict]) -> dict:
    """A manipulation task's dense signal: items in the container at the end of each episode (what the published
    PickOrange evaluation counts), items that were ever in it, and the mean with a normal 95 % interval. ``{}`` for a task
    without items."""
    placed = [_num(v["itemsInContainer"]) for v in scored if v.get("itemsInContainer") is not None]
    if not placed:
        return {}
    ever = [len(v.get("itemsEverInContainer") or []) for v in scored if v.get("itemsInContainer") is not None]
    n, mean = len(placed), statistics.mean(placed)
    half = 1.96 * statistics.stdev(placed) / math.sqrt(n) if n > 1 else 0.0
    total = max((_num(v.get("itemsTotal")) or 0 for v in scored), default=0)
    return {"itemsPlacedMean": round(mean, 3), "itemsPlacedCI95": [round(max(0.0, mean - half), 3), round(mean + half, 3)],
            "itemsEverMean": round(statistics.mean(ever), 3), "itemsTotal": int(total) or None,
            "itemsPlacedFraction": round(mean / total, 3) if total else None}


def aggregate(verdicts: list[dict]) -> dict:
    scored = [v for v in verdicts if v is not None and "success" in v]
    n = len(scored)
    k = sum(1 for v in scored if v["success"])
    lo, hi = wilson(k, n)
    durations = [v["durationS"] for v in scored if v["success"] and v.get("durationS") is not None]
    return {**items_stats(scored),
        "episodes": n,
        "successes": k,
        "successRate": round(k / n, 3) if n else None,
        "successRateCI95": [round(lo, 3), round(hi, 3)] if n else None,
        "meanDurationS": round(statistics.mean(durations), 1) if durations else None,
        "medianDurationS": round(statistics.median(durations), 1) if durations else None,
        "collisions": sum(v.get("collisions", 0) for v in scored),
        "falls": sum(v.get("falls", 0) for v in scored),
        "claimInconsistencies": sum(1 for v in scored if v.get("claimConsistent") is False),
    }


# ----------------------------------------------------------------------------- comparing two runs (design §5.11)


def _binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test of k successes in n trials at p = 0.5 (the McNemar exact test)."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test of the 2x2 table [[a, b], [c, d]] (successes / failures of two runs)."""
    n1, n2, k = a + b, c + d, a + c
    n = n1 + n2

    def p(x: int) -> float:
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    lo, hi = max(0, k - n2), min(k, n1)
    obs = p(a)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= obs * (1 + 1e-9)))


def paired_items(va: dict, vb: dict, common: list) -> dict | None:
    """Items in the container at the end, paired by episode: the mean difference (A - B) and an exact sign test on the
    episodes where they differ. A far more sensitive test than success when success needs every item."""
    pairs = [(_num(va[i].get("itemsInContainer")), _num(vb[i].get("itemsInContainer"))) for i in common]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    if not pairs:
        return None
    more_a, more_b = sum(1 for x, y in pairs if x > y), sum(1 for x, y in pairs if y > x)
    return {"paired": len(pairs), "meanA": round(statistics.mean(x for x, _ in pairs), 3),
            "meanB": round(statistics.mean(y for _, y in pairs), 3),
            "meanDiff": round(statistics.mean(x - y for x, y in pairs), 3), "moreA": more_a, "moreB": more_b,
            "pSign": round(_binom_two_sided(more_a, more_a + more_b), 4)}


def compare_runs(a: list[dict], b: list[dict], alpha: float = 0.05) -> dict:
    """Compare two runs episode by episode. ``a``/``b``: [{index, verdict}] of each run's scored episodes; runs of the
    same task, scene and seed have the same episode instances, so episodes pair by index.

    Paired: McNemar's exact test on the discordant pairs (only one of the two succeeded). Unpaired: Fisher's exact test on
    the success counts. Also mean duration of the episodes both succeeded in, falls and collisions. The verdict is
    "A better", "B better" or "no difference" at ``alpha`` (paired test when there are pairs, else Fisher)."""
    va = {e["index"]: e["verdict"] for e in a if e.get("verdict") and "success" in e["verdict"]}
    vb = {e["index"]: e["verdict"] for e in b if e.get("verdict") and "success" in e["verdict"]}
    common = sorted(set(va) & set(vb))
    only_a = sum(1 for i in common if va[i]["success"] and not vb[i]["success"])
    only_b = sum(1 for i in common if vb[i]["success"] and not va[i]["success"])
    both = [i for i in common if va[i]["success"] and vb[i]["success"]]
    ka, na = sum(1 for v in va.values() if v["success"]), len(va)
    kb, nb = sum(1 for v in vb.values() if v["success"]), len(vb)
    p_mcnemar = _binom_two_sided(only_a, only_a + only_b) if common else None
    p_fisher = fisher_exact(ka, na - ka, kb, nb - kb) if na and nb else None
    p = p_mcnemar if p_mcnemar is not None else p_fisher
    rate_a, rate_b = (ka / na if na else None), (kb / nb if nb else None)
    if p is None or p >= alpha or rate_a == rate_b:
        verdict = "no difference"
    else:
        verdict = "A better" if (only_a > only_b if common else (rate_a or 0) > (rate_b or 0)) else "B better"

    def mean(xs: list[float]) -> float | None:
        return round(statistics.mean(xs), 2) if xs else None
    dur_a = [va[i].get("durationS") for i in both if va[i].get("durationS") is not None]
    dur_b = [vb[i].get("durationS") for i in both if vb[i].get("durationS") is not None]
    return {"paired": len(common), "a": {"episodes": na, "successes": ka, "successRateCI95": [round(x, 3) for x in wilson(ka, na)],
                                        "falls": sum(v.get("falls", 0) for v in va.values()),
                                        "collisions": sum(v.get("collisions", 0) for v in va.values())},
            "b": {"episodes": nb, "successes": kb, "successRateCI95": [round(x, 3) for x in wilson(kb, nb)],
                  "falls": sum(v.get("falls", 0) for v in vb.values()),
                  "collisions": sum(v.get("collisions", 0) for v in vb.values())},
            "discordant": {"onlyA": only_a, "onlyB": only_b}, "pMcNemar": None if p_mcnemar is None else round(p_mcnemar, 4),
            "pFisher": None if p_fisher is None else round(p_fisher, 4), "alpha": alpha, "verdict": verdict,
            "bothSucceeded": len(both), "meanDurationBothS": {"a": mean(dur_a), "b": mean(dur_b)},
            "items": paired_items(va, vb, common),
            "episodesNeeded": episodes_needed(rate_a, rate_b) if rate_a is not None and rate_b is not None else None}


def episodes_needed(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int | None:
    """Episodes per run for a two-proportion test to detect p1 vs p2 (normal approximation); None if they are equal."""
    if abs(p1 - p2) < 1e-9:
        return None
    za, zb = 1.959964, 0.841621 if abs(power - 0.8) < 1e-9 else 1.281552
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p1 - p2) ** 2)
