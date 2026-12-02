"""Command line: python -m skillsmith <command>"""
from __future__ import annotations

import argparse
import sys

from . import analyze, write_skills
from .server import load_demo
from .transcripts import load_path


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="skillsmith", description="Mine Agent Skills from agent session logs")
    ap.add_argument("--transcripts", help="a Claude Code .jsonl file or a folder of them (default: the built-in 40 sample sessions)")
    ap.add_argument("--min-support", type=int, help="sessions a procedure must appear in (default: about 12 percent, at least 3)")
    ap.add_argument("--max-gap", type=int, default=2, help="unrelated steps allowed between two steps of a procedure")
    ap.add_argument("--min-len", type=int, default=3)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mine", help="find the repeated procedures and print them")
    p = sub.add_parser("generate", help="write the skills to a folder")
    p.add_argument("out")
    sub.add_parser("eval", help="trigger evaluation on held-out requests")
    a = ap.parse_args(argv)
    demo = not a.transcripts
    sessions = load_demo() if demo else load_path(a.transcripts)
    if len(sessions) < 4:
        sys.exit(f"found only {len(sessions)} usable episodes; need at least 4")
    from . import synth
    res = analyze(sessions, a.min_support, a.max_gap, a.min_len, holdout=0.0 if demo else 0.25, heldout_prompts=synth.heldout() if demo else None)
    s = res.stats
    print(f"{s['sessions']} sessions, {s['actions']} tool calls; {s['candidate_patterns']} frequent patterns -> {s['closed_patterns']} closed -> {s['skills']} skills "
          f"(min support {res.params['min_support']}, max gap {res.params['max_gap']})\n")
    if a.cmd == "mine":
        for sk in res.skills:
            print(f"{sk.name}: {sk.loose_support} sessions ({sk.support} exact), {len(sk.steps)} steps")
            print("   " + " > ".join(st.label for st in sk.steps))
            if sk.params:
                print("   parameters: " + ", ".join(f"{p.name} ({', '.join(map(str, p.examples[:2]))})" for p in sk.params))
        if res.recovery:
            r = res.recovery
            print(f"\nagainst the planted truth: recovered {len(r['recovered'])} of {len(r['discoverable'])} procedures, {r['spurious']} spurious, mean step F1 {r['mean_step_f1']}")
    elif a.cmd == "generate":
        files = write_skills(res, a.out)
        print(f"wrote {len(files)} files under {a.out}")
    elif a.cmd == "eval":
        t = res.trigger
        if not t["n"]:
            sys.exit("no held-out prompts (use more sessions)")
        print(f"{t['source']}\nthreshold {t['threshold']}; accuracy {t['accuracy']:.0%} on {t['n']} prompts; no-skill prompts handled correctly: {t['no_skill_correct']}/{t['no_skill_total']}\n")
        print(f"{'skill':<22}{'precision':>10}{'recall':>8}{'tp':>5}{'fp':>5}{'fn':>5}")
        for n, p in t["per_skill"].items():
            f = lambda x: "-" if x is None else f"{x:.0%}"
            print(f"{n:<22}{f(p['precision']):>10}{f(p['recall']):>8}{p['tp']:>5}{p['fp']:>5}{p['fn']:>5}")


if __name__ == "__main__":
    main()
