import json

import pytest

from skillsmith.transcripts import (abstract_bash, abstract_call, load_path, parse_claude_code, parse_native, parse_text, path_role, Session, Action)


# ---------------------------------------------------------------------------- abstraction
@pytest.mark.parametrize("cmd,symbol", [
    ("git status --short", "bash:git status"),
    ("git commit -m 'x'", "bash:git commit"),
    ("pytest tests/test_a.py -q", "bash:pytest"),
    ("python -m pytest -x", "bash:pytest"),
    ("uv run pytest", "bash:pytest"),
    ("python scripts/deploy.py --env=staging", "bash:deploy.py"),
    ("docker build -t reg/a:v1 .", "bash:docker build"),
    ("kubectl -n staging rollout status deployment/a", "bash:kubectl rollout"),
    ("sudo systemctl restart nginx", "bash:systemctl restart"),
    ("FOO=1 BAR=2 make test", "bash:make test"),
    ("./scripts/release.sh patch", "bash:release.sh"),
])
def test_bash_symbols(cmd, symbol):
    assert abstract_bash(cmd)[0][0] == symbol


def test_chains_pipes_and_cd():
    got = abstract_bash("cd app && git add -A && git commit -m 'a && b' | cat; ls")
    assert [g[0] for g in got] == ["bash:git add", "bash:git commit", "bash:ls"]      # cd is dropped, the quoted && is not a separator, the pipe stays with its command
    assert got[1][2] == "git commit -m 'a && b'"


def test_splitter_does_not_swallow_the_character_after_a_separator():
    """Regression: after ';' or a newline the next character used to be skipped (node -> ode)."""
    assert [g[0] for g in abstract_bash("git status\nnode x.js; pwd && ls -la")] == ["bash:git status", "bash:node", "bash:ls"]


def test_heredocs_and_shell_plumbing_are_not_commands():
    cmd = "node - <<'EOF'\nconst a = 1\nawait run()\nEOF"
    assert [g[0] for g in abstract_bash(cmd)] == ["bash:node"]
    assert abstract_bash("for i in 1 2; do echo hi; sleep 1; done") == []
    assert abstract_bash("set -e\nexport A=1\nif [ -f x ]; then echo y; fi") == []


def test_quoted_multiline_script_is_one_command():
    got = abstract_bash('node -e "const a=1;\nawait x()" && ls')
    assert [g[0] for g in got] == ["bash:node", "bash:ls"]


@pytest.mark.parametrize("path,role", [
    ("tests/test_x.py", "test"), ("src/app/x.spec.ts", "test"), ("src/a.py", "source"), ("requirements.txt", "manifest"), ("package.json", "manifest"),
    (".github/workflows/ci.yml", "ci"), ("README.md", "docs"), ("docs/guide.txt", "docs"), ("Dockerfile", "config"), ("config/app.yaml", "config"), ("data.bin", "other"),
])
def test_path_roles(path, role):
    assert path_role(path) == role


def test_tool_calls_abstract_by_kind():
    assert abstract_call("Read", {"file_path": "tests/test_a.py"})[0][0] == "read:test"
    assert abstract_call("Edit", {"file_path": "src/a.py", "new_string": "x"})[0][:2] == ("edit:source", {"path": "src/a.py", "detail": "x"})
    assert abstract_call("Grep", {"pattern": "foo"})[0][0] == "search"
    assert abstract_call("mcp__github__create_issue", {"title": "t"})[0][0] == "mcp:github.create_issue"
    assert abstract_call("Task", {"subagent_type": "Explore"})[0][0] == "agent:Explore"
    assert abstract_call("WebFetch", {"url": "http://x"})[0][0] == "web"
    assert abstract_call("TodoWrite", {"todos": []}) == []                       # planning chatter is ignored


# ---------------------------------------------------------------------------- folding
def _acts(*items):
    return [Action(sym, {}, sym, i, ok) for i, (sym, ok) in enumerate(items)]


def test_retries_and_repeats_fold():
    s = Session("s", "x", _acts(("bash:pytest", False), ("bash:pytest", True), ("read:source", True), ("read:source", True), ("edit:source", True)))
    assert s.symbols() == ["bash:pytest", "read:source", "edit:source"]
    assert len(s.symbols(collapse=False)) == 5


def test_a_failed_call_that_was_not_retried_is_kept():
    s = Session("s", "x", _acts(("bash:pytest", False), ("read:test", True), ("bash:pytest", True)))
    assert s.symbols() == ["bash:pytest", "read:test", "bash:pytest"]


# ---------------------------------------------------------------------------- formats
def _lines(*objs):
    return [json.dumps(o) for o in objs]


def test_native_format_with_labels_and_results():
    ss = parse_native(_lines(
        {"session": "a", "type": "user", "text": "Deploy payments"},
        {"session": "a", "type": "tool_use", "id": "1", "name": "Bash", "input": {"command": "pytest -q"}},
        {"session": "a", "type": "tool_result", "id": "1", "ok": False, "output": "1 failed"},
        {"session": "a", "type": "tool_use", "id": "2", "name": "Read", "input": {"file_path": "src/a.py"}},
        {"session": "a", "type": "tool_result", "id": "2", "ok": True, "output": "def"},
        {"session": "a", "type": "meta", "label": "deploy"},
        {"session": "b", "type": "user", "text": "just chatting"},
    ))
    assert len(ss) == 1                                        # b has no tool calls
    s = ss[0]
    assert s.intent == "Deploy payments" and s.label == "deploy" and [a.ok for a in s.actions] == [False, True] and s.actions[0].output == "1 failed"


def test_claude_code_format_makes_one_episode_per_user_prompt():
    def tu(i, name, inp):
        return {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": i, "name": name, "input": inp}]}}

    def tr(i, text, err=False):
        return {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": text, "is_error": err}]}}

    log = _lines(
        {"type": "user", "message": {"role": "user", "content": "Fix the failing test"}},
        tu("t1", "Bash", {"command": "pytest -q"}), tr("t1", "1 failed", True),
        tu("t2", "Read", {"file_path": "tests/test_a.py"}), tr("t2", "ok"),
        {"type": "user", "isMeta": True, "message": {"role": "user", "content": "meta noise"}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": "<system-reminder>ignore</system-reminder>"}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": "Now bump requests"}]}},
        tu("t3", "Bash", {"command": "pip list --outdated"}), tr("t3", "requests"),
        tu("t4", "Edit", {"file_path": "requirements.txt", "new_string": "requests==2"}), tr("t4", "ok"),
        {"type": "file-history-snapshot", "snapshot": {}},
    )
    ss = parse_claude_code(log, "/x/abc12345.jsonl")
    assert [s.intent for s in ss] == ["Fix the failing test", "Now bump requests"]
    assert ss[0].id == "abc12345.1" and [a.symbol for a in ss[0].actions] == ["bash:pytest", "read:test"] and ss[0].actions[0].ok is False
    assert [a.symbol for a in ss[1].actions] == ["bash:pip list", "edit:manifest"]


def test_format_autodetection_and_garbage():
    native = "\n".join(_lines({"session": "a", "type": "user", "text": "hello there"}, {"session": "a", "type": "tool_use", "id": "1", "name": "Bash", "input": {"command": "ls"}},
                             {"session": "a", "type": "tool_use", "id": "2", "name": "Bash", "input": {"command": "git status"}}))
    assert len(parse_text(native)) == 1
    assert parse_text("not json\n{broken") == []
    assert parse_text("") == []


def test_load_path_reads_folders_and_skips_unreadable_files(tmp_path, events):
    (tmp_path / "sub").mkdir()
    text = "\n".join(json.dumps(e) for e in events)
    (tmp_path / "sub" / "a.jsonl").write_text(text, encoding="utf-8")
    (tmp_path / "b.jsonl").write_bytes(b"\xff\xfe garbage \x00\x01")
    (tmp_path / "c.txt").write_text("ignored", encoding="utf-8")
    ss = load_path(tmp_path)
    assert len(ss) == 40
    assert len(load_path(tmp_path / "sub" / "a.jsonl")) == 40
    with pytest.raises(ValueError):
        load_path(tmp_path / "missing")
