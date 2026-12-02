"""Turn a mined pattern into an Agent Skill: SKILL.md, a script, a trigger eval file.

What is inferred, and how:

* **Which runs count.** The strict runs are those where the whole pattern occurs in order. *Loose* runs miss at most one step; they
  are used to tell optional steps from required ones and to collect more example requests.
* **Parameters.** For each step the literal command or path of every strict run is split into fragments; fragments that differ
  between runs become slots, and slots that take the same values in the same runs become one parameter (``service`` appears in
  the pytest path, the image name and the health URL).
* **Name and description.** From the requests of the runs: terms that are frequent there and rare elsewhere.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from .mining import MiningResult, Pattern, _lcs
from .textutil import STOP, stem, terms, words
from .transcripts import Session

ENTITIES = ("service", "module", "package", "dependency", "endpoint", "route", "repo", "repository", "branch", "environment", "env", "cluster", "database",
            "table", "function", "class", "file", "library", "version", "tag", "image", "queue", "topic")
FRAG = re.compile(r"[A-Za-z0-9]+|[^A-Za-z0-9]+")
VERSION = re.compile(r"^v?\d+(\.\d+)+([-+.\w]*)$")
MAJORITY = 0.6
MAX_EXAMPLES = 6
SYN = {"route": "endpoint", "repo": "repository", "env": "environment", "dependency": "package", "library": "package", "deployment": "service", "lib": "package", "pkg": "package"}
SKILL_OVERHEAD_TOKENS = 80          # what invoking a skill costs, to net against the tool calls it replaces
RESERVED = ("anthropic", "claude")


# ---------------------------------------------------------------------------- templates
def _frags(s: str) -> list[str]:
    return FRAG.findall(s)


def infer_template(values: list[str]) -> tuple[list[tuple[str, object]], list[list[str]]]:
    """``values``: one literal per run. Returns (template, slot_values) where template is a list of ("const", text) | ("slot", index)
    and slot_values[i] is the list of values slot i takes across the runs."""
    if len(set(values)) == 1:
        return [("const", values[0])], []
    top, cnt = Counter(values).most_common(1)[0]
    if cnt >= 4 and cnt >= MAJORITY * len(values):
        return [("const", top)], []          # one value in most runs; the rest is stray noise (an unrelated read that got aligned), not a parameter
    fr = [_frags(v) for v in values]
    same_shape = len({len(f) for f in fr}) == 1 and all(
        all(not f[i][0].isalnum() == (not fr[0][i][0].isalnum()) for i in range(len(f))) and (f[i] == fr[0][i] for i in range(len(f))) for f in fr)
    if same_shape:
        n = len(fr[0])
        isvar = []
        for i in range(n):
            col = {f[i] for f in fr}
            delim = not fr[0][i][0].isalnum()
            if delim and len(col) > 1:
                same_shape = False
                break
            isvar.append(len(col) > 1)
    if not same_shape:
        return [("slot", 0)], [list(values)]
    # merge variable fragments separated only by constant . - _ (a version number is one value, not three)
    tpl: list[tuple[str, object]] = []
    slots: list[list[str]] = []
    i = 0
    while i < n:
        if isvar[i]:
            j = i
            while j + 2 < n and isvar[j + 2] and not isvar[j + 1] and fr[0][j + 1] in (".", "-", "_"):
                j += 2
            slots.append(["".join(f[i:j + 1]) for f in fr])
            tpl.append(("slot", len(slots) - 1))
            i = j + 1
        else:
            tpl.append(("const", fr[0][i]))
            i += 1
    return tpl, slots


def _canon(vals) -> tuple:
    return tuple(re.sub(r"[-_ ]", "", str(v)).lower() for v in vals)


@dataclass
class Param:
    name: str
    values: list                       # one per strict run
    examples: list = field(default_factory=list)
    from_request: bool = False         # the value appears in the user's request

    def to_dict(self) -> dict:
        return {"name": self.name, "examples": self.examples, "from_request": self.from_request}


@dataclass
class Step:
    index: int
    symbol: str
    label: str
    kind: str                          # "command" | "agent"
    template: str                      # the literal with ${PARAM} placeholders
    required: bool
    presence: float                    # fraction of loose runs that contain it
    expect: str = ""
    params: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Skill:
    name: str
    description: str
    pattern: tuple
    support: int
    loose_support: int
    sessions: list
    loose_sessions: list
    intents: list
    steps: list
    params: list
    trigger_terms: list
    also: list
    files: dict
    lint: list
    metrics: dict
    score: float = 0.0

    def to_dict(self, with_files: bool = True) -> dict:
        d = {"name": self.name, "description": self.description, "pattern": list(self.pattern), "support": self.support, "loose_support": self.loose_support,
             "sessions": self.sessions, "loose_sessions": self.loose_sessions, "intents": self.intents[:12], "steps": [s.to_dict() for s in self.steps],
             "params": [p.to_dict() for p in self.params], "trigger_terms": self.trigger_terms, "also": self.also, "lint": self.lint, "metrics": self.metrics,
             "score": round(self.score, 2)}
        if with_files:
            d["files"] = self.files
        return d


def step_label(symbol: str) -> str:
    if symbol.startswith("bash:"):
        return symbol[5:]
    kind, _, role = symbol.partition(":")
    names = {"read": "Read", "edit": "Edit", "write": "Write"}
    if kind in names:
        return f"{names[kind]} a {role} file"
    if symbol == "search":
        return "Search the code"
    return symbol.replace(":", " ")


# ---------------------------------------------------------------------------- the builder
def loose_runs(pattern: tuple, seqs: list[list[str]], strict: set) -> list[int]:
    """Sessions that contain all but at most one of the pattern's steps in order (plus every strict run)."""
    need = len(pattern) - 1
    out = []
    for i, s in enumerate(seqs):
        if i in strict or _lcs(pattern, tuple(s)) >= need:
            out.append(i)
    return out


def _unit(a) -> str:
    return a.text + (f" ⟂ {a.detail}" if a.detail else "")


def _sing(w: str) -> str:
    w = w.lower()
    return w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def _param_name(values: list, requests: list[str], hints: list[str], used: set, n: int, tmpl_unit: str) -> tuple[str, bool]:
    from_request = sum(1 for v, r in zip(values, requests) if str(v).lower() in r.lower()) >= 0.5 * len(values)
    name = ""
    if all(VERSION.match(str(v)) for v in values):
        name = "version"
    if not name:
        c: Counter = Counter()
        for v, r in zip(values, requests):
            ws = re.findall(r"[A-Za-z0-9_./-]+", r)
            for i, w in enumerate(ws):
                if w.lower().strip("/") == str(v).lower().strip("/"):
                    for nb in (ws[i + 1] if i + 1 < len(ws) else "", ws[i - 1] if i else ""):
                        s = _sing(nb)
                        if s in ENTITIES:
                            c[SYN.get(s, s)] += 1
        if c and c.most_common(1)[0][1] >= 0.4 * len(values):
            name = c.most_common(1)[0][0]
    if not name:
        for h in hints:
            w = _sing(h)
            if w in ENTITIES:
                name = SYN.get(w, w)
                break
    path_part = tmpl_unit.split(" ⟂ ")[0]
    if not name and "·" in path_part and re.search(r"\.(py|js|ts|go|rs|java)\b", path_part):
        name = "module"
    if not name and all(re.fullmatch(r"\d+", str(v)) for v in values):
        name = "number"
    if not name and from_request:
        name = "target"
    if not name:
        name = f"value{n}"
    base, k = name, 2
    while name in used:
        name, k = f"{base}{k}", k + 1
    return name, from_request


def build_skill(pat: Pattern, sessions: list[Session], seqs: list[list[str]], idf: dict, all_intents: list[str], taken: set, max_gap: int = 2) -> Skill:
    strict = sorted(pat.sessions)
    loose = loose_runs(pat.symbols, seqs, set(strict))
    requests = [sessions[i].intent for i in strict]

    # ---- templates and parameters
    cols: list[list[str]] = []
    for k in range(len(pat.symbols)):
        cols.append([_unit(sessions[i].sequence()[pat.alignments[i][k]]) for i in strict])
    tmpls = [infer_template(c) for c in cols]
    groups: dict[tuple, list[tuple[int, int]]] = {}
    for k, (tpl, slots) in enumerate(tmpls):
        for si, vals in enumerate(slots):
            groups.setdefault(_canon(vals), []).append((k, si))
    params: list[Param] = []
    slot_name: dict[tuple[int, int], str] = {}
    used: set = set()
    for n, (sig, members) in enumerate(groups.items(), 1):
        k0, s0 = members[0]
        vals = tmpls[k0][1][s0]
        tpl0 = tmpls[k0][0]
        hints = []
        for km, sm in members:
            left = ""
            for kind, v in tmpls[km][0]:
                if kind == "slot" and v == sm:
                    break
                if kind == "const":
                    m = re.findall(r"[A-Za-z]+", str(v))
                    left = m[-1] if m else left
            hints.append(left)
        unit = "".join(str(v) if kind == "const" else "·" for kind, v in tpl0)
        name, fr = _param_name(vals, requests, hints, used, n, unit)
        used.add(name)
        ex = []
        for v in vals:
            if v not in ex:
                ex.append(v)
        params.append(Param(name, vals, ex[:4], fr))
        for m in members:
            slot_name[m] = name

    steps: list[Step] = []
    for k, sym in enumerate(pat.symbols):
        tpl, slots = tmpls[k]
        text = "".join(str(v) if kind == "const" else "${" + slot_name[(k, int(v))].upper() + "}" for kind, v in tpl)
        text = text.split(" ⟂ ")[0] if sym.startswith("bash:") else text
        pres = sum(1 for i in loose if sym in seqs[i]) / max(len(loose), 1)
        outs = Counter(re.sub(r"\d+", "N", sessions[i].sequence()[pat.alignments[i][k]].output.strip())[:80] for i in strict)
        top, cnt = outs.most_common(1)[0] if outs else ("", 0)
        expect = top if top and cnt >= 0.6 * len(strict) and top not in ("ok", "edited") else ""
        names = sorted({n for (kk, _), n in slot_name.items() if kk == k})
        steps.append(Step(k + 1, sym, step_label(sym), "command" if sym.startswith("bash:") else "agent", text, pres >= 0.95, pres, expect, names))

    # ---- what runs often also contain
    extra: Counter = Counter()
    for i in strict:
        seq, al = sessions[i].symbols(), pat.alignments[i]
        inside = set(al)
        for j in range(max(0, al[0] - 1), al[-1] + 1):
            if j not in inside:
                extra[seq[j]] += 1
    also = [{"symbol": s, "runs": c} for s, c in extra.most_common(4) if c >= max(2, 0.25 * len(strict))]

    # ---- name, trigger terms, description
    reqs_loose = [sessions[i].intent for i in loose]
    others = [t for j, t in enumerate(all_intents) if j not in set(loose)]
    values = {str(v).lower() for p in params if p.from_request for v in p.values}
    ref = _distinctive(reqs_loose, others, values)
    name = _name(ref, pat.symbols, taken)
    taken.add(name)
    trig = [w for w, _, _ in ref[:8]]
    desc = _description(pat, steps, params, reqs_loose, strict_requests=requests, terms_=trig)

    cost = [sum(sessions[i].sequence()[p].cost for p in pat.alignments[i]) for i in strict]
    metrics = {"tool_calls_replaced": len(pat.symbols), "avg_tokens_in_calls": round(sum(cost) / len(cost)), "est_tokens_saved_per_run": max(0, round(sum(cost) / len(cost)) - SKILL_OVERHEAD_TOKENS),
               "share_of_sessions": round(len(loose) / max(len(seqs), 1), 3), "cohesion": round(pat.cohesion, 2)}
    sk = Skill(name, desc, pat.symbols, len(strict), len(loose), strict, loose, [sessions[i].intent for i in loose], steps, params, trig, also, {}, [], metrics, pat.score)
    sk.files = render_files(sk, len(seqs))
    sk.lint = lint(sk)
    return sk


def _distinctive(requests: list[str], others: list[str], skip: set) -> list[tuple[str, float, float]]:
    """Terms common in these requests and rare elsewhere, with the commonest surface form of each."""
    surf: dict[str, Counter] = {}
    df: Counter = Counter()
    pos: dict[str, list[float]] = {}
    for r in requests:
        seen = set()
        ws = [w for w in words(r) if w not in skip]
        for i, w in enumerate(ws):
            s = stem(w)
            surf.setdefault(s, Counter())[w] += 1
            seen.add(s)
            pos.setdefault(s, []).append(i / max(len(ws) - 1, 1))
        df.update(seen)
    odf: Counter = Counter()
    for r in others:
        odf.update({stem(w) for w in words(r)})
    n, m = max(len(requests), 1), max(len(others), 1)
    scored = []
    for s, c in df.items():
        if c / n < 0.25 or len(s) < 3:
            continue
        lift = (c / n) / ((odf[s] + 0.5) / (m + 1))
        scored.append((surf[s].most_common(1)[0][0], (c / n) * min(lift, 8.0), sum(pos[s]) / len(pos[s])))
    scored.sort(key=lambda t: (-t[1], t[0]))
    return scored


def _name(ref: list[tuple[str, float, float]], symbols: tuple, taken: set) -> str:
    cand = [w for w, _, _ in sorted(ref[:2], key=lambda t: t[2]) if not w.isdigit()]
    base = "-".join(cand) if cand else "-".join(re.sub(r"[^a-z0-9]+", "-", s.split(":")[-1].lower()).strip("-") for s in symbols[:2])
    base = re.sub(r"[^a-z0-9-]+", "-", base.lower()).strip("-")[:48] or "skill"
    if any(r in base for r in RESERVED):
        base = "workflow-" + base.replace("claude", "agent").replace("anthropic", "vendor")
    name, k = base, 2
    while name in taken:
        name, k = f"{base}-{k}", k + 1
    return name


def _description(pat, steps, params, reqs, strict_requests, terms_) -> str:
    def generalise(t: str) -> str:
        t = t.strip().rstrip(".!?")
        for p in params:
            if p.from_request:
                for v in sorted({str(v) for v in p.values}, key=len, reverse=True):
                    t = re.sub(rf"(?i)\b{re.escape(v)}\b", f"<{p.name}>", t)
        return t[:1].lower() + t[1:]

    chosen: list[str] = []
    covered: set = set()
    pool = sorted({generalise(r) for r in reqs}, key=lambda t: (-len(set(terms(t)) & set(terms_)), len(t)))
    for t in pool:
        new = set(terms(t)) & set(terms_) - covered
        if new or not chosen:
            chosen.append(t)
            covered |= set(terms(t)) & set(terms_)
        if len(chosen) == MAX_EXAMPLES:
            break
    for t in pool:                                                  # then the most different remaining phrasings
        if len(chosen) >= MAX_EXAMPLES:
            break
        if t not in chosen and all(len(set(terms(t)) & set(terms(c))) / max(len(set(terms(t)) | set(terms(c))), 1) < 0.6 for c in chosen):
            chosen.append(t)
    labels = [s.label for s in steps[:4]]
    summary = f"Repeats a {len(steps)}-step workflow seen in {len(pat.sessions)} sessions ({' > '.join(labels)}{' > ...' if len(steps) > 4 else ''})."
    kw = f" Key words: {', '.join(terms_[:8])}."
    while True:
        use = "Use when the user asks to " + (", ".join(f'"{c}"' for c in chosen[:-1]) + (" or " if len(chosen) > 1 else "") + f'"{chosen[-1]}"' if chosen else "run it") + "."
        desc = f"{summary} {use}{kw}"
        if len(desc) <= 1000 or len(chosen) <= 1:
            return desc[:1020]
        chosen.pop()


# ---------------------------------------------------------------------------- files
def _title(name: str) -> str:
    return name.replace("-", " ").capitalize()


def render_files(sk: Skill, n_sessions: int) -> dict:
    ps = {p.name for p in sk.params}
    lines = [f"---\nname: {sk.name}\ndescription: {sk.description}\n---\n", f"# {_title(sk.name)}\n",
             f"Mined from {sk.loose_support} of {n_sessions} sessions ({sk.loose_support / max(n_sessions, 1):.0%}); the whole sequence below occurred in order in {sk.support} of them. "
             f"Review it before relying on it: it describes what the agent did, not what it should have done.\n"]
    if sk.params:
        lines.append("## Parameters\n")
        for p in sk.params:
            src = " (given in the request)" if p.from_request else ""
            lines.append(f"- `{p.name}`{src}: e.g. {', '.join(f'`{e}`' for e in p.examples[:3])}")
        lines.append("")
    lines.append("## Steps\n")
    for s in sk.steps:
        opt = "" if s.required else f" *(optional: in {s.presence:.0%} of runs)*"
        target = s.template.split(" ⟂ ")[0]
        what = f"`{target}`" if target else s.label.lower()
        exp = f" Expect: `{s.expect}`." if s.expect else ""
        lines.append(f"{s.index}. **{s.label}**{opt}: {what}.{exp}")
    if any(s.kind == "command" for s in sk.steps):
        lines.append("\n`scripts/steps.sh` runs the command steps in order (agent steps are comments).\n")
    if sk.also:
        lines.append("## Often also seen\n")
        for a in sk.also:
            lines.append(f"- `{a['symbol']}` appeared in {a['runs']} of {sk.support} runs, between the steps above.")
        lines.append("")
    lines.append("## Evidence\n")
    lines.append(f"- Estimated tool-call tokens replaced per run: about {sk.metrics['avg_tokens_in_calls']} (a skill call costs about {SKILL_OVERHEAD_TOKENS}).")
    lines.append("- Example requests: " + "; ".join(f'"{i[:70]}"' for i in sk.intents[:3]) + ".")
    md = "\n".join(lines) + "\n"
    sh = ["#!/usr/bin/env bash", f"# {sk.name}: command steps mined from {sk.support} sessions. Generated by Skillsmith; read it before you run it.", "set -euo pipefail"]
    for p in sk.params:
        if any(p.name in s.params for s in sk.steps if s.kind == "command"):
            sh.append(f': "${{{p.name.upper()}:?set {p.name.upper()} (e.g. {p.examples[0] if p.examples else "..."})}}"')
    for s in sk.steps:
        if s.kind == "command":
            sh.append(f"# {s.index}. {s.label}" + ("" if s.required else " (optional)"))
            sh.append(s.template)
        else:
            sh.append(f"# {s.index}. [agent step] {s.label}" + (f" ({s.template.split(' ⟂ ')[0]})" if s.template else "") + ("" if s.required else " (optional)"))
    return {"SKILL.md": md, "scripts/steps.sh": "\n".join(sh) + "\n"}


def with_eval(sk: Skill, positives: list[str], negatives: list[str]) -> None:
    sk.files["tests/triggers.json"] = json.dumps({"skill": sk.name, "should_trigger": positives, "should_not_trigger": negatives}, indent=2) + "\n"


def lint(sk: Skill) -> list[str]:
    bad = []
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", sk.name) or len(sk.name) > 64:
        bad.append("name must be lowercase letters, digits and hyphens, at most 64 characters")
    if any(r in sk.name for r in RESERVED):
        bad.append("name contains a reserved word")
    if not sk.description or len(sk.description) > 1024:
        bad.append("description must be 1 to 1024 characters")
    if re.search(r"<[a-z/][^>]*>", sk.description) and re.search(r"</?(script|div|span|b|i|p|a)\b", sk.description):
        bad.append("description contains markup")
    md = sk.files.get("SKILL.md", "")
    if not md.startswith("---\nname: ") or "\ndescription: " not in md.split("---")[1]:
        bad.append("SKILL.md frontmatter is malformed")
    if md.count("\n") > 500:
        bad.append("SKILL.md is longer than 500 lines")
    if not sk.files.get("scripts/steps.sh", "").startswith("#!"):
        bad.append("script has no shebang")
    return bad


def build_all(result: MiningResult, sessions: list[Session], seqs: list[list[str]], max_gap: int = 2) -> list[Skill]:
    all_intents = [s.intent for s in sessions]
    taken: set = set()
    out = []
    for pat in result.selected:
        sk = build_skill(pat, sessions, seqs, result.idf, all_intents, taken, max_gap)
        positives = [i for i in sk.intents][:12]
        loose = set(sk.loose_sessions)
        negatives = [s.intent for j, s in enumerate(sessions) if j not in loose][:12]
        with_eval(sk, positives, negatives)
        out.append(sk)
    return out
