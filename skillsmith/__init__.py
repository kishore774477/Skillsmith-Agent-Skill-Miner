"""Skillsmith: mine reusable Agent Skills from agent session logs.

    from skillsmith import load_path, analyze
    sessions = load_path("~/.claude/projects")          # Claude Code logs, or the native JSONL format
    a = analyze(sessions, holdout=0.25)
    for sk in a.skills:
        print(sk.name, sk.support, "runs", [s.label for s in sk.steps])
        print(sk.files["SKILL.md"])
"""
from __future__ import annotations

from .analysis import Analysis, analyze, demo_analysis
from .transcripts import Session, load_path, parse_text

__version__ = "0.1.0"
__all__ = ["Analysis", "Session", "analyze", "demo_analysis", "load_path", "parse_text", "write_skills", "__version__"]


def write_skills(analysis: Analysis, folder) -> list[str]:
    """Write every skill as ``<folder>/<name>/SKILL.md`` (+ scripts/ and tests/). Returns the paths written."""
    from pathlib import Path
    out = []
    for sk in analysis.skills:
        for rel, text in sk.files.items():
            f = Path(folder) / sk.name / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text, encoding="utf-8", newline="\n")
            out.append(str(f))
    return out
