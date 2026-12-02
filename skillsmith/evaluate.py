"""Scoring what the miner recovers against the procedures that were planted in the sample transcripts."""
from __future__ import annotations

from collections import Counter

from . import synth
from .mining import _lcs, mine
from .transcripts import parse_native


def step_f1(found: tuple, truth: list[str]) -> float:
    if not found or not truth:
        return 0.0
    l = _lcs(tuple(found), tuple(truth))
    p, r = l / len(found), l / len(truth)
    return 2 * p * r / (p + r) if p + r else 0.0


def recovery(patterns: list, labels: list, min_support: int, truth: dict | None = None) -> dict:
    """``patterns``: selected Pattern objects; ``labels``: ground-truth label per session (same indexing as ``Pattern.sessions``)."""
    truth = truth or synth.truth()
    counts = Counter(labels)
    discoverable = sorted(l for l, c in counts.items() if l in truth and c >= min_support)
    rows, matched = [], set()
    for p in patterns:
        ls = Counter(labels[i] for i in p.sessions)
        top, n = ls.most_common(1)[0]
        purity = n / len(p.sessions)
        f1 = step_f1(p.symbols, truth.get(top, []))
        ok = top in truth and purity >= 0.7 and f1 >= 0.7
        if ok:
            matched.add(top)
        rows.append({"pattern": list(p.symbols), "label": top, "purity": round(purity, 2), "step_f1": round(f1, 2), "match": ok})
    return {"discoverable": discoverable, "recovered": sorted(matched & set(discoverable)), "missed": sorted(set(discoverable) - matched),
            "spurious": sum(1 for r in rows if not r["match"]), "found": len(rows), "rows": rows,
            "mean_step_f1": round(sum(r["step_f1"] for r in rows if r["match"]) / max(1, sum(1 for r in rows if r["match"])), 3),
            "support_counts": dict(counts)}


def run_synthetic(n: int, seed: int, noise: float, **mine_kw) -> dict:
    ss = parse_native(__import__("json").dumps(e) for e in synth.generate(n, seed, noise))
    res = mine([s.symbols() for s in ss], **mine_kw)
    return recovery(res.selected, [s.label for s in ss], res.params["min_support"])


def sweep(kind: str, values: list, seeds: int = 6, n: int = 40, noise: float = 0.12) -> dict:
    """Recovery of the planted procedures as the number of sessions or the noise level changes (mean over ``seeds`` generated sets)."""
    rec, spur, f1 = [], [], []
    for v in values:
        r = [run_synthetic(int(v) if kind == "sessions" else n, 1000 + s, noise if kind == "sessions" else float(v)) for s in range(seeds)]
        tot = sum(len(x["discoverable"]) for x in r)
        rec.append(sum(len(x["recovered"]) for x in r) / tot if tot else None)     # nothing was discoverable at this size
        spur.append(sum(x["spurious"] for x in r) / seeds)
        f1.append(sum(x["mean_step_f1"] for x in r) / seeds)
    return {"kind": kind, "values": list(values), "recovered": rec, "spurious": spur, "step_f1": f1, "seeds": seeds}
