"""The whole pipeline in one call: sessions -> sequences -> patterns -> skills -> trigger eval."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from . import evaluate as ev
from . import synth
from .mining import MiningResult, _lcs, mine
from .skills import Skill, build_all
from .transcripts import Session
from .trigger import Selector, evaluate as trigger_eval


@dataclass
class Analysis:
    sessions: list                          # every session (train + held-out)
    train: list                             # indices used for mining
    test: list                              # indices held out
    result: MiningResult
    skills: list
    selector: Selector
    trigger: dict
    stats: dict
    recovery: dict | None = None
    heldout_source: str = ""
    params: dict = field(default_factory=dict)

    def skill(self, name: str) -> Skill | None:
        return next((s for s in self.skills if s.name == name), None)

    def match_map(self) -> dict[str, dict]:
        """For every training session: which skill covers it and at which positions (for the session timeline)."""
        out: dict[str, dict] = {}
        for k, sk in enumerate(self.skills):
            pat = self.result.selected[k]
            for si, pos in pat.alignments.items():
                sid = self.sessions[self.train[si]].id
                out[sid] = {"skill": sk.name, "positions": pos, "color": k}
        return out


def split(n: int, holdout: float) -> tuple[list[int], list[int]]:
    if holdout <= 0 or n < 8:
        return list(range(n)), []
    k = max(2, round(1 / holdout))
    test = [i for i in range(n) if i % k == k - 1]
    return [i for i in range(n) if i not in set(test)], test


def analyze(sessions: list[Session], min_support: int | None = None, max_gap: int = 2, min_len: int = 3, holdout: float = 0.0, heldout_prompts: list[dict] | None = None,
            max_skills: int = 12, min_info: float = 1.2) -> Analysis:
    train, test = split(len(sessions), holdout)
    tr = [sessions[i] for i in train]
    seqs = [s.symbols() for s in tr]
    res = mine(seqs, min_support, max_gap, min_len, min_info=min_info, max_skills=max_skills)
    skills = build_all(res, tr, seqs, max_gap)
    background = [s.intent for s in tr]
    sel = Selector(skills, background)

    # threshold from training requests only
    in_skill = {i for sk in skills for i in sk.loose_sessions}
    sel.calibrate({sk.name: sk.intents for sk in skills}, [tr[i].intent for i in range(len(tr)) if i not in in_skill])

    # held-out prompts: given (sample transcripts) or behavioural (the held-out sessions that contain a skill's pattern)
    source, prompts = "", []
    labels = [s.label for s in tr]
    has_truth = any(labels) and any(l and l != "one-off" for l in labels)
    if heldout_prompts is not None:
        source = "held-out prompts written from a different phrasing pool"
        procs = {}
        for k, sk in enumerate(skills):
            top = Counter(labels[i] for i in sk.sessions).most_common(1)[0][0] if has_truth else None
            procs.setdefault(top, sk.name)
        for p in heldout_prompts:
            lab = p["label"]
            prompts.append({**p, "label": procs.get(lab, f"missing:{lab}") if lab != "none" else "none"})
    elif test:
        source = f"{len(test)} held-out sessions (every {round(1 / holdout)}th), labelled by whether they contain a skill's steps"
        for i in test:
            sq = tuple(sessions[i].symbols())
            best, bl = None, 0
            for sk in skills:
                l = _lcs(sk.pattern, sq)
                if l >= len(sk.pattern) - 1 and l > bl:
                    best, bl = sk.name, l
            prompts.append({"prompt": sessions[i].intent, "label": best or "none", "kind": "held-out session"})
    names = [s.name for s in skills]
    trig = trigger_eval(sel, prompts, names) if prompts else {"n": 0, "per_skill": {}, "confusion": {}, "misses": [], "rows": [], "accuracy": None, "chooser": sel.name, "billed": False,
                                                                "no_skill_correct": 0, "no_skill_total": 0}
    trig["unmined"] = sum(1 for p in prompts if str(p["label"]).startswith("missing:"))
    trig["source"] = source
    trig["threshold"] = sel.threshold

    covered = sum(len(p.alignments[i]) for p in res.selected for i in p.alignments)
    total_actions = sum(len(s) for s in seqs)
    # a session counts as covered by the first skill that matches it; steps are counted once
    seen: dict[tuple, bool] = {}
    for p in res.selected:
        for i, pos in p.alignments.items():
            for q in pos:
                seen[(i, q)] = True
    stats = {"sessions": len(sessions), "mined": len(tr), "held_out": len(test), "actions": sum(len(s.actions) for s in sessions), "after_folding": total_actions,
             "closed_patterns": len(res.patterns), "candidate_patterns": res.candidates, "skills": len(skills), "step_coverage": round(len(seen) / max(total_actions, 1), 3),
             "sessions_with_skill": len({i for p in res.selected for i in p.alignments}), "tokens_saved_per_run": {sk.name: sk.metrics["est_tokens_saved_per_run"] for sk in skills}}
    rec = None
    if has_truth:
        rec = ev.recovery(res.selected, labels, res.params["min_support"])
    return Analysis(sessions, train, test, res, skills, sel, trig, stats, rec, source, {**res.params, "holdout": holdout})


def demo_analysis(n: int = 40, seed: int = 42, noise: float = 0.12, **kw) -> tuple[list[Session], Analysis]:
    from .transcripts import parse_native
    import json
    sessions = parse_native(json.dumps(e) for e in synth.generate(n, seed, noise))
    return sessions, analyze(sessions, heldout_prompts=synth.heldout(), **kw)
