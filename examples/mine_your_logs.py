r"""Mine skills from agent logs and write them out.

    python examples/mine_your_logs.py                                   # the built-in 40 sample sessions
    python examples/mine_your_logs.py "C:\Users\you\.claude\projects" out/skills
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skillsmith import analyze, load_path, synth, write_skills            # noqa: E402
from skillsmith.server import load_demo                                    # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else None
out = sys.argv[2] if len(sys.argv) > 2 else "out/skills"

sessions = load_path(path) if path else load_demo()
a = analyze(sessions, holdout=0.25 if path else 0.0, heldout_prompts=None if path else synth.heldout())
print(f"{a.stats['sessions']} sessions -> {len(a.skills)} skills; {a.stats['step_coverage']:.0%} of steps are inside a skill\n")
for sk in a.skills:
    print(f"{sk.name}: {sk.loose_support} sessions, parameters {[p.name for p in sk.params]}")
    print("   " + " > ".join(s.label for s in sk.steps))
if a.trigger["n"]:
    print(f"\ntrigger accuracy on {a.trigger['n']} held-out prompts: {a.trigger['accuracy']:.0%}")
print(f"\nwrote {len(write_skills(a, out))} files under {out}")
