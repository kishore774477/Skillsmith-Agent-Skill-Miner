"""Tiny text helpers shared by skill naming and the trigger model."""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = {"the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "on", "at", "for", "and", "or", "it", "its", "this", "that", "do", "does", "did", "what",
        "which", "who", "how", "when", "where", "should", "can", "could", "would", "with", "be", "been", "by", "from", "as", "about", "me", "my", "our", "you", "your",
        "i", "we", "if", "then", "than", "so", "not", "no", "any", "all", "please", "need", "needs", "want", "like", "id", "get", "make", "take", "look", "just",
        "again", "now", "today", "new", "latest", "time", "us", "up", "out", "into", "some", "has", "have", "had", "there", "their", "them", "also", "one", "s"}
_W = re.compile(r"[a-z][a-z0-9]+|\d+")


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and not w.endswith("ss"):
            return w[: -len(suf)]
    return w


def words(text: str) -> list[str]:
    return [w for w in _W.findall(text.lower()) if w not in STOP]


def terms(text: str) -> list[str]:
    return [stem(w) for w in words(text)]


def idf_table(docs: list[list[str]]) -> dict[str, float]:
    n = len(docs)
    df: Counter = Counter()
    for d in docs:
        df.update(set(d))
    return {t: math.log((n + 1) / (c + 0.5)) + 1.0 for t, c in df.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def vec(tokens: list[str], idf: dict[str, float], default_idf: float = 1.0) -> dict[str, float]:
    c = Counter(tokens)
    return {t: (1 + math.log(n)) * idf.get(t, default_idf) for t, n in c.items()}
