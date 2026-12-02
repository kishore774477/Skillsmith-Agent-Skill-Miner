"""Trigger evaluation: when a user asks for something, does the *right* skill get picked, and no skill when none applies?

A model chooses among skills by reading their names and descriptions. ``Selector`` is an offline stand-in for that choice: it
scores how much of a request's informative vocabulary a skill's description covers, and picks the best skill if it clears a
threshold and a margin. The threshold is set from the *training* requests only. ``ClaudeSelector`` asks a real model the same
question (billed; opt-in). Everything is measured on prompts that were not used to build or tune the skills.
"""
from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .textutil import idf_table, terms


QUESTION_PENALTY = 0.5
QUESTION_WORDS = {"what", "why", "how", "which", "who", "where", "when", "explain", "show", "describe", "summarise", "summarize", "list", "tell", "is", "are", "does", "do", "did"}


def is_question(prompt: str) -> bool:
    """Informational requests (what / why / explain / show ...) ask for an answer, not for a procedure to be run."""
    w = re.findall(r"[a-z']+", prompt.lower())
    return bool(w) and w[0] in QUESTION_WORDS


def _doc(skill) -> str:
    return f"{skill.name.replace('-', ' ')}. {skill.description}"


@dataclass
class Decision:
    prompt: str
    chosen: str | None
    scores: dict
    margin: float
    reason: str

    def to_dict(self) -> dict:
        return {"prompt": self.prompt, "chosen": self.chosen, "scores": {k: round(v, 3) for k, v in self.scores.items()}, "margin": round(self.margin, 3), "reason": self.reason}


class Selector:
    """Lexical skill chooser. ``score = idf mass of the request's terms found in the description / idf mass of all its known terms``."""

    name = "offline-lexical"
    billed = False

    def __init__(self, skills: list, background: list[str], threshold: float | None = None, margin: float = 0.08):
        self.skills = skills
        self.docs = {s.name: set(terms(_doc(s))) for s in skills}
        corpus = [terms(b) for b in background] + [list(d) for d in self.docs.values()]
        self.idf = idf_table(corpus)
        self.known = set(self.idf)
        self.margin = margin
        self.threshold = 0.5 if threshold is None else threshold

    def scores(self, prompt: str) -> dict:
        ts = [t for t in set(terms(prompt)) if t in self.known]
        total = sum(self.idf[t] for t in ts)
        if not total:
            return {s.name: 0.0 for s in self.skills}
        gate = QUESTION_PENALTY if is_question(prompt) else 1.0
        return {n: gate * sum(self.idf[t] for t in ts if t in d) / total for n, d in self.docs.items()}

    def decide(self, prompt: str) -> Decision:
        sc = self.scores(prompt)
        ranked = sorted(sc.items(), key=lambda kv: -kv[1])
        if not ranked:
            return Decision(prompt, None, sc, 0.0, "no skills")
        top, second = ranked[0][1], (ranked[1][1] if len(ranked) > 1 else 0.0)
        if top < self.threshold:
            return Decision(prompt, None, sc, top - second, f"best match {top:.2f} is below the threshold {self.threshold:.2f}")
        if top - second < self.margin:
            return Decision(prompt, None, sc, top - second, f"too close to call ({top:.2f} vs {second:.2f})")
        return Decision(prompt, ranked[0][0], sc, top - second, f"{top:.2f} >= {self.threshold:.2f}, clear of the runner-up by {top - second:.2f}")

    def choose(self, prompt: str) -> str | None:
        return self.decide(prompt).chosen

    def calibrate(self, positives: dict[str, list[str]], negatives: list[str]) -> float:
        """Set the threshold from training requests: between the weak end of the positives and the strong end of the negatives."""
        pos = sorted(self.scores(p).get(k, 0.0) for k, ps in positives.items() for p in ps)
        neg = sorted(max(self.scores(n).values(), default=0.0) for n in negatives)
        if not pos:
            return self.threshold
        lo = pos[int(0.2 * (len(pos) - 1))]
        hi = neg[int(0.9 * (len(neg) - 1))] if neg else 0.0
        mid = (lo + hi) / 2 if hi < lo else hi + 0.02                       # clean gap: split it; overlap: favour precision
        self.threshold = round(min(0.7, max(0.2, mid)), 3)
        return self.threshold


# ---------------------------------------------------------------------------- a real model as the chooser
SYSTEM = ("You route requests to skills. Each skill has a name and a description saying when to use it. Given a user request, reply with exactly the name of the "
          "single skill that should be used, or NONE if no skill applies. No explanation.")


def claude_available() -> bool:
    if os.getenv("SKILLSMITH_DISABLE_CLAUDE") == "1":
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def claude_models() -> list[str]:
    return [m.strip() for m in os.getenv("SKILLSMITH_ANTHROPIC_MODELS", "claude-opus-5-5").split(",") if m.strip()]


FALLBACK = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}


class ClaudeSelector:
    billed = True

    def __init__(self, skills: list, model: str, client=None):
        self.skills, self.model, self.name = skills, model, f"claude:{model}"
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client

    def choose(self, prompt: str) -> str | None:
        import anthropic
        catalog = "\n".join(f"- {s.name}: {s.description}" for s in self.skills)
        params = dict(model=self.model, max_tokens=40, system=SYSTEM, messages=[{"role": "user", "content": f"Skills:\n{catalog}\n\nRequest: {prompt}"}],
                      output_config={"effort": os.getenv("SKILLSMITH_ANTHROPIC_EFFORT", "low")})
        try:
            resp = (self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
                    if self.model in FALLBACK else self.client.messages.create(**params))
        except anthropic.RateLimitError as e:
            raise RuntimeError(f"Claude rate limit: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"Claude API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise RuntimeError("could not reach the Claude API") from e
        text = " ".join(b.get("text", "") for b in resp.to_dict()["content"] if b.get("type") == "text").strip()
        names = {s.name for s in self.skills}
        found = [n for n in re.findall(r"[a-z0-9][a-z0-9-]*", text.lower()) if n in names]
        return found[0] if found else None


# ---------------------------------------------------------------------------- the harness
def evaluate(chooser, prompts: list[dict], skill_names: list[str]) -> dict:
    """``prompts``: [{"prompt", "label"}] where label is a skill name or "none". Returns precision/recall per skill, the confusion matrix and every miss."""
    rows = []
    for p in prompts:
        got = chooser.choose(p["prompt"])
        rows.append({"prompt": p["prompt"], "label": p["label"], "chosen": got or "none", "ok": (got or "none") == p["label"], "kind": p.get("kind", "")})
    labels = skill_names + ["none"]
    conf = {a: {b: 0 for b in labels} for a in labels}
    for r in rows:
        if r["label"] in conf:
            conf[r["label"]][r["chosen"] if r["chosen"] in conf[r["label"]] else "none"] += 1
    per = {}
    for n in skill_names:
        tp = sum(1 for r in rows if r["label"] == n and r["chosen"] == n)
        fn = sum(1 for r in rows if r["label"] == n and r["chosen"] != n)
        fp = sum(1 for r in rows if r["label"] != n and r["chosen"] == n)
        pr = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn) if tp + fn else None
        f1 = 2 * pr * rc / (pr + rc) if pr and rc else (0.0 if tp + fn + fp else None)
        per[n] = {"tp": tp, "fp": fp, "fn": fn, "n": tp + fn, "precision": pr, "recall": rc, "f1": f1}
    none_rows = [r for r in rows if r["label"] == "none"]
    return {"chooser": getattr(chooser, "name", "custom"), "n": len(rows), "accuracy": sum(r["ok"] for r in rows) / max(len(rows), 1), "per_skill": per, "confusion": conf,
            "misses": [r for r in rows if not r["ok"]], "rows": rows, "no_skill_correct": sum(r["ok"] for r in none_rows), "no_skill_total": len(none_rows),
            "billed": bool(getattr(chooser, "billed", False))}
