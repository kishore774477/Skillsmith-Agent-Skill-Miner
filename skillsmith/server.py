"""FastAPI app: the miner API and the dashboard."""
from __future__ import annotations

import io
import json
import os
import threading
import zipfile
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from . import evaluate as ev
from . import synth
from .analysis import Analysis, analyze
from .transcripts import Session, load_path, parse_text
from .trigger import ClaudeSelector, claude_available, claude_models
from .trigger import evaluate as trigger_eval

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("SKILLSMITH_DATA", ROOT / "data"))
SWEEP_SESSIONS = [8, 12, 16, 20, 30, 40, 60, 80]
SWEEP_NOISE = [0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8]


class MineReq(BaseModel):
    min_support: int | None = None
    max_gap: int = 2
    min_len: int = 3
    holdout: float | None = None


class TriggerReq(BaseModel):
    prompt: str


class ClaudeReq(BaseModel):
    model: str
    n: int = 30


class ImportReq(BaseModel):
    text: str | None = None
    path: str | None = None


def load_demo() -> list[Session]:
    f = DATA / "sessions.jsonl"
    if not f.exists():
        synth.write_jsonl(synth.generate(), f)
    return parse_text(f.read_text(encoding="utf-8"), str(f))


def create_app(transcripts: str | None = None, precompute: bool = True) -> FastAPI:
    st: dict = {"sweeps": {}, "computing": False}

    def run(req: MineReq | None = None) -> Analysis:
        req = req or MineReq()
        demo = st["source"] == "demo"
        hold = req.holdout if req.holdout is not None else (0.0 if demo else 0.25)
        a = analyze(st["sessions"], req.min_support, req.max_gap, req.min_len, hold, synth.heldout() if demo and hold == 0 else None)
        st["a"] = a
        st["req"] = req.model_dump()
        return a

    def load(sessions: list[Session], source: str) -> Analysis:
        st["sessions"], st["source"] = sessions, source
        return run(MineReq())

    if transcripts or os.getenv("SKILLSMITH_TRANSCRIPTS"):
        path = transcripts or os.getenv("SKILLSMITH_TRANSCRIPTS")
        load(load_path(path), Path(path).name or "transcripts")
    else:
        load(load_demo(), "demo")

    if precompute:
        def work():
            st["computing"] = True
            try:
                st["sweeps"]["sessions"] = ev.sweep("sessions", SWEEP_SESSIONS)
                st["sweeps"]["noise"] = ev.sweep("noise", SWEEP_NOISE)
            finally:
                st["computing"] = False
        threading.Thread(target=work, daemon=True).start()

    app = FastAPI(title="Skillsmith", version=__version__, description="Mines reusable Agent Skills from agent session logs.")
    app.state.get = lambda: st

    def A() -> Analysis:
        return st["a"]

    @app.get("/api/meta")
    def meta():
        a = A()
        return {"version": __version__, "source": st["source"], "stats": a.stats, "params": a.params, "request": st["req"], "has_truth": a.recovery is not None,
                "claude": [{"name": m} for m in claude_models()] if claude_available() else [], "sweeps_ready": "noise" in st["sweeps"],
                "heldout_source": a.heldout_source}

    @app.get("/api/sessions")
    def sessions():
        a = A()
        mm = a.match_map()
        held = {a.sessions[i].id for i in a.test}
        out = []
        for s in a.sessions:
            d = s.to_dict()
            d.pop("actions")
            d["held_out"] = s.id in held
            d["match"] = mm.get(s.id)
            out.append(d)
        return out

    @app.get("/api/session/{sid}")
    def session(sid: str):
        s = next((x for x in A().sessions if x.id == sid), None)
        if s is None:
            raise HTTPException(404, f"no such session {sid}")
        d = s.to_dict()
        d["match"] = A().match_map().get(sid)
        d["actions"] = [{"symbol": a.symbol, "text": a.text[:300], "ok": a.ok, "output": a.output[:160]} for a in s.actions]
        return d

    @app.post("/api/mine")
    def mine_(req: MineReq):
        if req.min_support is not None and not 2 <= req.min_support <= 200:
            raise HTTPException(400, "min_support must be between 2 and 200")
        if not 0 <= req.max_gap <= 6 or not 2 <= req.min_len <= 12:
            raise HTTPException(400, "max_gap must be 0-6 and min_len 2-12")
        if req.holdout is not None and not 0 <= req.holdout <= 0.5:
            raise HTTPException(400, "holdout must be between 0 and 0.5")
        a = run(req)
        return {"stats": a.stats, "params": a.params, "skills": [s.name for s in a.skills]}

    @app.get("/api/patterns")
    def patterns():
        a = A()
        out = []
        for p in a.result.patterns[:120]:
            d = p.to_dict()
            d["sessions"] = [a.sessions[a.train[i]].id for i in p.sessions]
            out.append(d)
        return {"params": a.result.params, "candidates": a.result.candidates, "closed": len(a.result.patterns), "patterns": out}

    @app.get("/api/skills")
    def skills():
        return [s.to_dict(with_files=False) for s in A().skills]

    @app.get("/api/skill/{name}")
    def skill(name: str):
        sk = A().skill(name)
        if sk is None:
            raise HTTPException(404, f"no such skill {name}")
        a = A()
        d = sk.to_dict()
        d["runs"] = [{"session": a.sessions[a.train[i]].id, "intent": a.sessions[a.train[i]].intent, "strict": i in set(sk.sessions)} for i in sk.loose_sessions]
        d["values"] = [{"session": a.sessions[a.train[i]].id, **{p.name: p.values[k] for p in sk.params}} for k, i in enumerate(sk.sessions)]
        return d

    def zip_of(names: list[str]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for n in names:
                sk = A().skill(n)
                for rel, text in sk.files.items():
                    z.writestr(f"{sk.name}/{rel}", text)
        return buf.getvalue()

    @app.get("/api/skill/{name}/zip")
    def skill_zip(name: str):
        if A().skill(name) is None:
            raise HTTPException(404, f"no such skill {name}")
        return Response(zip_of([name]), media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="{name}.zip"'})

    @app.get("/api/export.zip")
    def export_zip():
        return Response(zip_of([s.name for s in A().skills]), media_type="application/zip", headers={"Content-Disposition": 'attachment; filename="skills.zip"'})

    @app.post("/api/export")
    def export():
        out = DATA / "export"
        written = []
        for sk in A().skills:
            for rel, text in sk.files.items():
                f = out / sk.name / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(text, encoding="utf-8", newline="\n")
                written.append(str(f.relative_to(out)).replace("\\", "/"))
        return {"folder": str(out), "files": written}

    @app.get("/api/recovery")
    def recovery():
        if A().recovery is None:
            raise HTTPException(404, "no ground truth for this data")
        return A().recovery

    @app.get("/api/trigger_eval")
    def trigger_eval_():
        return A().trigger

    @app.post("/api/trigger")
    def trigger(req: TriggerReq):
        if not req.prompt.strip():
            raise HTTPException(400, "give a prompt")
        d = A().selector.decide(req.prompt.strip()).to_dict()
        d["threshold"] = A().selector.threshold
        return d

    @app.post("/api/eval_claude")
    def eval_claude(req: ClaudeReq):
        if not claude_available() or req.model not in claude_models():
            raise HTTPException(400, f"model '{req.model}' is not available (set ANTHROPIC_API_KEY)")
        a = A()
        if not a.skills or not a.trigger.get("rows"):
            raise HTTPException(400, "no skills or held-out prompts to evaluate")
        if not 1 <= req.n <= 80:
            raise HTTPException(400, "n must be between 1 and 80")
        rows = [{"prompt": r["prompt"], "label": r["label"], "kind": r.get("kind", "")} for r in a.trigger["rows"]]
        rows = rows[:: max(1, len(rows) // req.n)][: req.n]
        try:
            return trigger_eval(ClaudeSelector(a.skills, req.model), rows, [s.name for s in a.skills])
        except RuntimeError as e:
            raise HTTPException(502, str(e))

    @app.get("/api/sweeps")
    def sweeps():
        return {**st["sweeps"], "computing": st["computing"]}

    @app.post("/api/import")
    def import_(req: ImportReq):
        try:
            sessions = parse_text(req.text, "pasted") if req.text else load_path(req.path) if req.path else None
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))
        if sessions is None:
            raise HTTPException(400, "paste transcripts or give a file or folder path")
        if len(sessions) < 4:
            raise HTTPException(400, f"found only {len(sessions)} usable episodes; need at least 4 (an episode is one user request followed by at least 2 tool calls)")
        a = load(sessions, Path(req.path).name if req.path else "pasted")
        return {"stats": a.stats, "skills": [s.name for s in a.skills]}

    @app.post("/api/reset")
    def reset():
        a = load(load_demo(), "demo")
        return {"stats": a.stats}

    @app.get("/")
    def index():
        return FileResponse(ROOT / "web" / "index.html")

    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
    return app
