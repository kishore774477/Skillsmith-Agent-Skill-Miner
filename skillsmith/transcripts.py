"""Agent session logs -> episodes of abstract actions.

Two input formats are read:

* **Claude Code logs** (``~/.claude/projects/**/*.jsonl``): ``type: user | assistant`` lines whose ``message.content`` holds
  ``tool_use`` and ``tool_result`` blocks. Every real user prompt starts a new *episode*; the tool calls until the next prompt
  belong to it.
* **Native format** (one JSON object per line): ``{"session", "type": "user" | "tool_use" | "tool_result" | "meta", ...}``.

Each tool call is then *abstracted*: ``Bash: git commit -m "x"`` becomes the symbol ``bash:git commit``, ``Read src/app.py``
becomes ``read:source``. The symbols are what the miner sees; the arguments are kept aside so that the parts that vary
between runs can become the skill's parameters.
"""
from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

IGNORED_TOOLS = {"TodoWrite", "ToolSearch", "ExitPlanMode", "EnterPlanMode", "TaskCreate", "TaskUpdate", "TaskList", "TaskGet", "SlashCommand",
                 "mcp__ccd_turn__update_plan", "mcp__ccd_turn__wrap_up", "mcp__ccd_session__mark_chapter"}
SUBCOMMAND_TOOLS = {"git", "npm", "pnpm", "yarn", "pip", "pip3", "docker", "kubectl", "helm", "terraform", "gh", "cargo", "go", "make", "poetry", "uv",
                    "aws", "gcloud", "az", "systemctl", "dotnet", "mvn", "gradle", "conda", "brew", "apt", "winget"}
EDIT_TOOLS = {"Edit": "edit", "MultiEdit": "edit", "NotebookEdit": "edit", "Write": "write", "StrReplace": "edit"}
READ_TOOLS = {"Read": "read", "View": "read", "NotebookRead": "read"}
SEARCH_TOOLS = {"Grep", "Glob", "Search", "LS"}

# shell plumbing and boilerplate that says nothing about what a procedure does
SHELL_NOISE = {"if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done", "case", "esac", "function", "break", "continue", "return", "exit", "{", "}", "(", ")",
               "[", "[[", "!", "set", "export", "source", "echo", "printf", "true", "false", "sleep", "pwd", "clear", "eof", "wait", "trap", "unset", "local", "read", ":"}
PROGRAM = re.compile(r"^[A-Za-z0-9_.+~:/\-]+$")

MANIFESTS = {"package.json", "package-lock.json", "pyproject.toml", "poetry.lock", "pipfile", "cargo.toml", "go.mod", "go.sum", "pom.xml", "gemfile", "build.gradle"}


def path_role(path: str) -> str:
    p = path.replace("\\", "/").lower()
    name = p.rsplit("/", 1)[-1]
    if name in MANIFESTS or re.match(r"requirements.*\.txt$", name):
        return "manifest"
    if "/.github/workflows/" in "/" + p or name in ("jenkinsfile", ".gitlab-ci.yml") or p.startswith(".github/"):
        return "ci"
    if re.search(r"(^|/)(tests?|__tests__|spec)/", p) or name.startswith("test_") or re.search(r"(_test\.\w+|\.test\.\w+|\.spec\.\w+)$", name) or name == "conftest.py":
        return "test"
    if name.startswith("dockerfile") or name.startswith("docker-compose") or name.startswith(".env") or re.search(r"\.(ya?ml|toml|ini|cfg|json|conf)$", name):
        return "config"
    if re.search(r"\.(md|rst|txt|adoc)$", name) or re.search(r"(^|/)docs?/", p):
        return "docs"
    if re.search(r"\.(py|js|jsx|ts|tsx|go|rs|java|kt|rb|php|c|cc|cpp|h|cs|swift|sh|sql|css|html|vue)$", name):
        return "source"
    return "other"


@dataclass
class Action:
    symbol: str
    args: dict                 # slot -> literal value, e.g. {"--env": "staging", "arg1": "payments"}
    text: str                  # the full literal (command line or path), for templates
    step: int                  # index of the originating tool call
    detail: str = ""           # what an edit wrote (first 200 chars)
    ok: bool = True
    output: str = ""
    cost: int = 0              # rough tokens of the call and its result


@dataclass
class Session:
    id: str
    intent: str
    actions: list = field(default_factory=list)        # list[Action], un-collapsed
    label: str | None = None                           # ground truth for evaluation only; never used for mining
    source: str = ""
    events: int = 0

    def sequence(self, collapse: bool = True) -> list[Action]:
        """The actions the miner sees: retries are folded (a failed call followed by the same call counts once) and immediate repeats merged."""
        if not collapse:
            return list(self.actions)
        out: list[Action] = []
        acts = self.actions
        for i, a in enumerate(acts):
            if not a.ok and i + 1 < len(acts) and acts[i + 1].symbol == a.symbol:
                continue                                  # a failed attempt that was retried
            if out and out[-1].symbol == a.symbol:
                out[-1] = a                               # keep the later one: it is the one that finished the job
                continue
            out.append(a)
        return out

    def symbols(self, collapse: bool = True) -> list[str]:
        return [a.symbol for a in self.sequence(collapse)]

    def to_dict(self, collapse: bool = True) -> dict:
        return {"id": self.id, "intent": self.intent, "label": self.label, "source": self.source, "n_actions": len(self.actions),
                "actions": [{"symbol": a.symbol, "text": a.text[:200], "ok": a.ok, "step": a.step} for a in self.actions],
                "sequence": [a.symbol for a in self.sequence(collapse)]}


# ---------------------------------------------------------------------------- abstraction
def _split_commands(cmd: str) -> list[str]:
    """Split a command line on ``&&``, ``;`` and newlines that are outside quotes (a quoted multi-line script is one command)."""
    cmd = _strip_heredocs(cmd)
    parts, cur, q, i = [], [], "", 0
    while i < len(cmd):
        c = cmd[i]
        if q:
            if c == q and (i == 0 or cmd[i - 1] != "\\"):
                q = ""
            cur.append(c)
        elif c in "'\"":
            q = c
            cur.append(c)
        elif c in ";\n" or cmd.startswith("&&", i):
            parts.append("".join(cur))
            cur = []
            if c == "&":
                i += 1                                          # the second ampersand of &&
        else:
            cur.append(c)
        i += 1
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def _strip_heredocs(cmd: str) -> str:
    """Drop what a heredoc feeds in (``node - <<'EOF' ... EOF``): it is data or a script, not a sequence of shell commands."""
    out, skip = [], None
    for line in cmd.split("\n"):
        if skip is not None:
            if line.strip() == skip:
                skip = None
            continue
        m = re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?", line)
        if m:
            skip = m.group(1)
            line = line[:m.start()]
        out.append(line)
    return "\n".join(out)


def _tokens(seg: str) -> list[str]:
    try:
        return shlex.split(seg, posix=True)
    except ValueError:
        return seg.split()


def abstract_bash(cmd: str) -> list[tuple[str, dict, str]]:
    """A shell command line -> [(symbol, args, literal)] (one per command in a ``&&`` / ``;`` chain; pipes stay with their first command)."""
    out = []
    for seg in _split_commands(cmd):
        toks = _tokens(seg)
        for stop in ("|", ">", ">>", "2>&1", "<", "2>/dev/null"):
            if stop in toks:
                toks = toks[:toks.index(stop)]
        lit = " ".join(shlex.quote(t) if re.search(r"\s", t) else t for t in toks)
        while toks and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", toks[0]):
            toks = toks[1:]                               # FOO=bar command
        if not toks or toks[0] == "cd":
            continue
        k = 0
        while k < len(toks):
            t = toks[k]
            if t in ("sudo", "time", "env", "nohup", "npx", "pipx"):
                k += 1
            elif t in ("uv", "poetry") and k + 1 < len(toks) and toks[k + 1] == "run":
                k += 2
            elif t in ("python", "python3", "py") and k + 2 < len(toks) and toks[k + 1] == "-m":
                k += 2
                break
            elif t in ("python", "python3", "py") and k + 1 < len(toks) and not toks[k + 1].startswith("-"):
                k += 1                                    # python path/to/script.py -> the script is the verb
                break
            else:
                break
        k = min(k, len(toks) - 1)
        if toks[k].lower() in SHELL_NOISE or not PROGRAM.match(toks[k]):
            continue
        verb = toks[k].replace("\\", "/").rsplit("/", 1)[-1]
        verb = re.sub(r"\.(exe|cmd|bat)$", "", verb)
        rest = toks[k + 1:]
        symbol = f"bash:{verb}"
        if verb in SUBCOMMAND_TOOLS:
            while rest and rest[0].startswith("-") and len(rest[0]) > 1:
                rest = rest[1:] if "=" in rest[0] else rest[2:] if len(rest) > 1 and not rest[1].startswith("-") else rest[1:]
            if rest:
                symbol += f" {rest[0]}"
                rest = rest[1:]
        args: dict = {}
        pos = 0
        for t in rest:
            if t.startswith("--") and "=" in t:
                k2, v = t.split("=", 1)
                args[k2] = v
            elif not t.startswith("-") or re.match(r"^-\d", t):
                pos += 1
                args[f"arg{pos}"] = t
        out.append((symbol, args, lit))
    return out


def abstract_call(tool: str, inp: dict) -> list[tuple[str, dict, str]]:
    inp = inp if isinstance(inp, dict) else {}
    if tool in IGNORED_TOOLS:
        return []
    if tool in ("Bash", "bash", "PowerShell", "Shell", "run_command", "execute_bash"):
        return abstract_bash(str(inp.get("command") or inp.get("cmd") or ""))
    path = str(inp.get("file_path") or inp.get("path") or inp.get("notebook_path") or "")
    if tool in READ_TOOLS or tool in EDIT_TOOLS:
        verb = READ_TOOLS.get(tool) or EDIT_TOOLS[tool]
        body = str(inp.get("new_string") or inp.get("content") or inp.get("new_source") or "")[:200] if verb != "read" else ""
        return [(f"{verb}:{path_role(path)}", {"path": path, "detail": body}, path)]
    if tool in SEARCH_TOOLS:
        pat = str(inp.get("pattern") or inp.get("query") or "")
        return [("search", {"pattern": pat}, pat)]
    if tool in ("Task", "Agent"):
        return [(f"agent:{inp.get('subagent_type') or 'general'}", {}, str(inp.get("description") or ""))]
    if tool in ("WebFetch", "WebSearch"):
        return [("web", {"query": str(inp.get("url") or inp.get("query") or "")}, str(inp.get("url") or inp.get("query") or ""))]
    if tool.startswith("mcp__"):
        parts = tool.split("__")
        return [(f"mcp:{parts[1]}.{parts[-1]}" if len(parts) >= 3 else f"mcp:{tool}", {}, json.dumps(inp)[:200])]
    return [(tool.lower(), {}, json.dumps(inp, default=str)[:200])]


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") if isinstance(b, dict) and b.get("type") == "text" else (b if isinstance(b, str) else "") for b in content)
    return ""


def _cost(inp, out: str) -> int:
    return (len(json.dumps(inp, default=str)) + len(out)) // 4


# ---------------------------------------------------------------------------- builders
class _Builder:
    def __init__(self):
        self.sessions: list[Session] = []
        self.cur: Session | None = None
        self.pending: dict[str, list[Action]] = {}
        self.n = 0

    def start(self, sid: str, intent: str, label=None, source="") -> None:
        self.finish()
        self.cur = Session(sid, intent.strip(), label=label, source=source)

    def call(self, cid: str | None, tool: str, inp: dict) -> None:
        if self.cur is None:
            return
        self.cur.events += 1
        acts = []
        for symbol, args, text in abstract_call(tool, inp):
            a = Action(symbol, args, text, detail=str(args.get("detail", "")), step=len(self.cur.actions), cost=_cost(inp, ""))
            self.cur.actions.append(a)
            acts.append(a)
        self.pending[cid or f"_{len(self.pending)}"] = acts
        self.last = cid or f"_{len(self.pending) - 1}"

    def result(self, cid: str | None, ok: bool, output: str) -> None:
        acts = self.pending.get(cid or getattr(self, "last", ""), [])
        for a in acts:
            a.ok = ok
            a.output = output[:300]
            a.cost += len(output) // 4

    def finish(self) -> None:
        if self.cur is not None and len(self.cur.actions) >= 2 and self.cur.intent:
            self.sessions.append(self.cur)
        self.cur, self.pending = None, {}


def _is_real_prompt(text: str) -> bool:
    t = text.strip()
    return bool(t) and not t.startswith("<") and not t.startswith("Caveat:") and not t.startswith("[Request interrupted") and len(t) > 3


def parse_claude_code(lines, source: str = "") -> list[Session]:
    b = _Builder()
    sid = (Path(source).stem if source else "s")[:8]
    for ln in lines:
        try:
            o = json.loads(ln)
        except (ValueError, TypeError):
            continue
        if not isinstance(o, dict) or o.get("type") not in ("user", "assistant"):
            continue
        m = o.get("message")
        if not isinstance(m, dict) or o.get("isMeta"):
            continue
        content = m.get("content")
        if o["type"] == "user":
            if isinstance(content, str) or (isinstance(content, list) and any(isinstance(x, dict) and x.get("type") == "text" for x in content) and not any(isinstance(x, dict) and x.get("type") == "tool_result" for x in content)):
                text = _text_of(content)
                if _is_real_prompt(text):
                    b.n += 1
                    b.start(f"{sid}.{b.n}", text[:400], source=source)
                continue
            for blk in content if isinstance(content, list) else []:
                if isinstance(blk, dict) and blk.get("type") == "tool_result":
                    b.result(blk.get("tool_use_id"), not blk.get("is_error"), _text_of(blk.get("content")))
        elif isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    b.call(blk.get("id"), str(blk.get("name") or ""), blk.get("input") or {})
    b.finish()
    return b.sessions


def parse_native(lines, source: str = "") -> list[Session]:
    b = _Builder()
    order: list[str] = []
    meta: dict[str, dict] = {}
    by_sid: dict[str, list[dict]] = {}
    for ln in lines:
        try:
            o = json.loads(ln)
        except (ValueError, TypeError):
            continue
        if not isinstance(o, dict) or "session" not in o:
            continue
        sid = str(o["session"])
        if sid not in by_sid:
            order.append(sid)
            by_sid[sid] = []
        if o.get("type") == "meta":
            meta[sid] = o
        else:
            by_sid[sid].append(o)
    for sid in order:
        evs = by_sid[sid]
        intent = next((e.get("text", "") for e in evs if e.get("type") == "user" and _is_real_prompt(e.get("text", ""))), "")
        b.start(sid, intent, label=(meta.get(sid) or {}).get("label"), source=source)
        for e in evs:
            if e.get("type") == "tool_use":
                b.call(e.get("id"), str(e.get("name") or ""), e.get("input") or {})
            elif e.get("type") == "tool_result":
                b.result(e.get("id"), bool(e.get("ok", True)), str(e.get("output") or ""))
        b.finish()
    return b.sessions


def parse_text(text: str, source: str = "") -> list[Session]:
    lines = [l for l in text.splitlines() if l.strip()]
    head = next((json.loads(l) for l in lines[:50] if l.lstrip().startswith("{") and _loads_ok(l)), {})
    if any(_loads_ok(l) and "session" in json.loads(l) and "message" not in json.loads(l) for l in lines[:20]):
        return parse_native(lines, source)
    return parse_claude_code(lines, source) if head else []


def _loads_ok(l: str) -> bool:
    try:
        return isinstance(json.loads(l), dict)
    except ValueError:
        return False


def _long(p: Path) -> str:
    """Windows refuses paths over 260 characters unless they carry the extended-length prefix."""
    s = str(p.resolve())
    prefix = "\\\\?\\"
    return prefix + s if os.name == "nt" and not s.startswith(prefix) and len(s) > 240 else s


def load_path(path: str | Path, limit_files: int = 300, max_bytes: int = 60_000_000) -> list[Session]:
    """Sessions from a file, or from every ``*.jsonl`` under a folder (newest ``limit_files`` of them). Unreadable files are skipped."""
    p = Path(path).expanduser()
    if not p.exists():
        raise ValueError(f"no such file or folder: {p}")
    files: list[tuple[float, str]] = []
    if p.is_file():
        files = [(0.0, _long(p))]
    else:
        for dirpath, _, names in os.walk(_long(p)):
            for n in names:
                if n.endswith(".jsonl"):
                    f = os.path.join(dirpath, n)
                    try:
                        files.append((os.stat(f).st_mtime, f))
                    except OSError:
                        continue
    files.sort()
    out, total = [], 0
    for _, f in files[-limit_files:]:
        try:
            total += os.stat(f).st_size
            if total > max_bytes:
                break
            with open(f, encoding="utf-8", errors="ignore") as fh:
                out.extend(parse_text(fh.read(), f.replace("\\\\?\\", "")))
        except OSError:
            continue
    return out
