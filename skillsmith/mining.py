"""Sequence mining: which procedures do sessions repeat?

``prefixspan`` finds every action sequence that occurs, in order, in at least ``min_support`` sessions, with at most ``max_gap``
unrelated actions between two consecutive steps (so an extra file read in the middle does not break a procedure). Support is
counted in *sessions*, not occurrences. ``closed`` keeps only patterns that no longer pattern with the same supporting sessions
contains. ``select`` then picks a small set of non-overlapping, informative patterns to turn into skills.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Pattern:
    symbols: tuple
    sessions: tuple                       # indices of supporting sessions
    score: float = 0.0
    info: float = 0.0
    cohesion: float = 1.0
    alignments: dict = field(default_factory=dict)      # session index -> positions of the steps in the collapsed sequence
    reason: str = ""

    @property
    def support(self) -> int:
        return len(self.sessions)

    def to_dict(self) -> dict:
        return {"symbols": list(self.symbols), "support": self.support, "sessions": list(self.sessions), "score": round(self.score, 3), "info": round(self.info, 3),
                "cohesion": round(self.cohesion, 3), "reason": self.reason}


def prefixspan(seqs: list[list[str]], min_support: int, max_gap: int = 2, min_len: int = 3, max_len: int = 12, max_patterns: int = 20000) -> dict[tuple, set]:
    """All frequent sequential patterns with a gap limit. Returns ``{pattern: set(session indices)}``.

    A pattern's occurrences are tracked as, per session, the set of positions where it can *end*; extending it looks at the next
    ``max_gap + 1`` positions after each possible end. That makes the support exact under the gap constraint (a greedy
    left-most match would miss occurrences).
    """
    found: dict[tuple, set] = {}
    if min_support < 1:
        raise ValueError("min_support must be at least 1")

    def grow(pattern: tuple, ends: dict) -> None:
        if len(found) >= max_patterns:
            return
        if len(pattern) >= min_len:
            found[pattern] = set(ends)
        if len(pattern) >= max_len:
            return
        nxt: dict[str, dict[int, set]] = defaultdict(lambda: defaultdict(set))
        for s, es in ends.items():
            seq = seqs[s]
            for e in es:
                for j in range(e + 1, min(len(seq), e + 2 + max_gap)):
                    nxt[seq[j]][s].add(j)
        for item in sorted(nxt):
            d = nxt[item]
            if len(d) >= min_support:
                grow(pattern + (item,), d)

    first: dict[str, dict[int, set]] = defaultdict(lambda: defaultdict(set))
    for s, seq in enumerate(seqs):
        for j, item in enumerate(seq):
            first[item][s].add(j)
    for item in sorted(first):
        if len(first[item]) >= min_support:
            grow((item,), first[item])
    return found


def is_subsequence(small: tuple, big: tuple) -> bool:
    it = iter(big)
    return all(x in it for x in small)


def closed(found: dict[tuple, set]) -> dict[tuple, set]:
    """Drop patterns contained in a longer pattern supported by exactly the same sessions."""
    by_sup: dict[frozenset, list[tuple]] = defaultdict(list)
    for p, s in found.items():
        by_sup[frozenset(s)].append(p)
    out = {}
    for sup, pats in by_sup.items():
        pats.sort(key=len, reverse=True)
        keep: list[tuple] = []
        for p in pats:
            if not any(len(q) > len(p) and is_subsequence(p, q) for q in keep):
                keep.append(p)
        for p in keep:
            out[p] = set(sup)
    return out


def align(pattern: tuple, seq: list[str], max_gap: int = 2) -> list[int] | None:
    """Positions of ``pattern`` in ``seq`` honouring the gap limit; of all matches, the tightest one."""
    best: list[int] | None = None

    def go(k: int, start: int, acc: list[int]) -> None:
        nonlocal best
        if k == len(pattern):
            if best is None or acc[-1] - acc[0] < best[-1] - best[0]:
                best = list(acc)
            return
        hi = len(seq) if k == 0 else min(len(seq), start + 1 + max_gap + 1)
        lo = 0 if k == 0 else start + 1
        for j in range(lo, hi):
            if seq[j] == pattern[k]:
                acc.append(j)
                go(k + 1, j, acc)
                acc.pop()

    go(0, -1, [])
    return best


def symbol_idf(seqs: list[list[str]]) -> dict[str, float]:
    n = len(seqs)
    df: dict[str, int] = defaultdict(int)
    for s in seqs:
        for x in set(s):
            df[x] += 1
    return {x: math.log((n + 1) / (c + 0.5)) for x, c in df.items()}


@dataclass
class MiningResult:
    patterns: list                      # every closed pattern, best first
    selected: list                      # the patterns chosen as skills
    n_sessions: int
    params: dict
    candidates: int                     # patterns before the closed filter
    idf: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"params": self.params, "n_sessions": self.n_sessions, "candidates": self.candidates, "closed": len(self.patterns),
                "patterns": [p.to_dict() for p in self.patterns[:200]], "selected": [p.to_dict() for p in self.selected]}


MIN_DISTINCT = 3


def auto_support(n: int) -> int:
    return max(3, round(0.12 * n))


def mine(seqs: list[list[str]], min_support: int | None = None, max_gap: int = 2, min_len: int = 3, max_len: int = 12, min_info: float = 1.2,
         max_skills: int = 12) -> MiningResult:
    n = len(seqs)
    ms = min_support or auto_support(n)
    params = {"min_support": ms, "max_gap": max_gap, "min_len": min_len, "max_len": max_len, "min_info": min_info}
    if n == 0:
        return MiningResult([], [], 0, params, 0)
    found = prefixspan(seqs, ms, max_gap, min_len, max_len)
    cl = closed(found)
    idf = symbol_idf(seqs)
    pats: list[Pattern] = []
    for p, sup in cl.items():
        al = {}
        for s in sup:
            a = align(p, seqs[s], max_gap)
            if a is not None:
                al[s] = a
        if len(al) < ms:
            continue
        info = sum(max(idf.get(x, 0.0), 0.0) for x in p)
        coh = sum(len(p) / (a[-1] - a[0] + 1) for a in al.values()) / len(al)
        pats.append(Pattern(p, tuple(sorted(al)), score=len(al) * info * coh, info=info, cohesion=coh, alignments=al))
    pats.sort(key=lambda q: (-q.score, -len(q.symbols), q.symbols))
    selected: list[Pattern] = []
    for q in pats:
        if len(selected) >= max_skills:
            q.reason = "limit of skills reached"
            continue
        if len(set(q.symbols)) < MIN_DISTINCT:
            q.reason = f"only {len(set(q.symbols))} distinct steps: a loop, not a procedure"
            continue
        if q.info < min_info or sum(max(idf.get(x, 0.0), 0.0) for x in q.symbols) / len(q.symbols) < 0.3:
            q.reason = "generic: made of steps that nearly every session does"
            continue
        sub = next((c for c in selected if is_subsequence(q.symbols, c.symbols)), None)
        if sub is not None:
            q.reason = f"already inside the chosen pattern of {len(sub.symbols)} steps"
            continue
        ov = next((c for c in selected if len(set(q.sessions) & set(c.sessions)) / len(q.sessions) >= 0.6 and _lcs(q.symbols, c.symbols) / len(q.symbols) >= 0.6), None)
        if ov is not None:
            q.reason = "the same procedure as a higher-scoring pattern"
            continue
        same = next((c for c in selected if len(set(q.symbols) & set(c.symbols)) / len(set(q.symbols)) >= 0.75
                     and sum(1 for i in q.sessions if _lcs(c.symbols, tuple(seqs[i])) >= len(c.symbols) - 1) / len(q.sessions) >= 0.5), None)
        if same is not None:
            q.reason = "the same steps in a different order or with one missing: another view of a chosen skill"
            continue
        taken = set().union(*(set(c.sessions) for c in selected)) if selected else set()
        if selected and len(set(q.sessions) & taken) / len(q.sessions) >= 0.8 and max(_lcs(q.symbols, c.symbols) / len(q.symbols) for c in selected) >= 0.25:
            q.reason = "its sessions are already explained by the chosen skills"          # another view of the same procedure, or a motif shared by two of them
            continue
        q.reason = "selected"
        selected.append(q)
    return MiningResult(pats, selected, n, params, len(found), idf)


def _lcs(a: tuple, b: tuple) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]
