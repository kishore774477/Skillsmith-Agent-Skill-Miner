import json
import re
import shutil
import subprocess
import types

import anthropic
import httpx
import pytest

from skillsmith import trigger as T
from skillsmith import write_skills
from skillsmith.skills import infer_template, lint, step_label
from skillsmith.trigger import ClaudeSelector, Selector, evaluate, is_question


# ---------------------------------------------------------------------------- templates and parameters
def test_constant_literals_have_no_slots():
    tpl, slots = infer_template(["pytest -q", "pytest -q", "pytest -q"])
    assert tpl == [("const", "pytest -q")] and slots == []


def test_one_varying_word_becomes_one_slot():
    vals = ["pytest tests/test_payments.py -q", "pytest tests/test_auth.py -q", "pytest tests/test_cart.py -q"]
    tpl, slots = infer_template(vals)
    assert slots == [["payments", "auth", "cart"]]
    assert "".join(str(v) if k == "const" else "{}" for k, v in tpl) == "pytest tests/test_{}.py -q"


def test_a_version_number_is_one_value_not_three():
    vals = [f"docker push reg/app:v{a}.{b}.{c}" for a, b, c in [(1, 2, 3), (2, 0, 9), (1, 4, 0), (3, 1, 1)]]
    tpl, slots = infer_template(vals)
    assert len(slots) == 1 and slots[0][0] == "v1.2.3"


def test_a_value_that_dominates_is_a_constant_not_a_parameter():
    """One stray aligned step (an unrelated file read) must not turn a fixed path into a parameter."""
    vals = ["src/routes.py"] * 6 + ["src/cart.py", "src/ledger.py"]
    tpl, slots = infer_template(vals)
    assert tpl == [("const", "src/routes.py")] and slots == []


def test_different_shapes_fall_back_to_one_whole_value_slot():
    tpl, slots = infer_template(["git commit -m 'a b'", "git commit -m 'fix the thing now please'", "git commit -m x"])
    assert len(slots) == 1 and len(slots[0]) == 3


# ---------------------------------------------------------------------------- the generated skills
def test_four_skills_with_valid_structure(analysis):
    assert len(analysis.skills) == 4
    names = [s.name for s in analysis.skills]
    assert len(set(names)) == 4
    for sk in analysis.skills:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", sk.name) and len(sk.name) <= 64
        assert 0 < len(sk.description) <= 1024 and "Use when the user asks to" in sk.description
        assert sk.lint == [] and lint(sk) == []
        assert set(sk.files) == {"SKILL.md", "scripts/steps.sh", "tests/triggers.json"}


def test_skill_md_has_parseable_frontmatter_and_the_steps(analysis):
    for sk in analysis.skills:
        md = sk.files["SKILL.md"]
        m = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n", md)
        assert m and m.group(1) == sk.name and m.group(2) == sk.description
        assert md.count("\n") < 500
        for st in sk.steps:
            assert f"{st.index}. **{st.label}**" in md


def test_deploy_skill_has_the_right_parameters_and_command_template(analysis):
    sk = next(s for s in analysis.skills if "deploy" in s.name or "staging" in s.name)
    assert [s.symbol for s in sk.steps] == ["bash:git status", "bash:pytest", "bash:docker build", "bash:docker push", "bash:kubectl set", "bash:kubectl rollout", "bash:curl"]
    names = {p.name for p in sk.params}
    assert "service" in names and "version" in names
    build = sk.steps[2].template
    assert build == "docker build -t registry.internal/${SERVICE}:${VERSION} services/${SERVICE}"       # one parameter, used three times
    assert sk.steps[4].template.endswith("-n staging")                                                   # constants stay literal


def test_steps_that_are_sometimes_skipped_are_optional(analysis):
    sk = next(s for s in analysis.skills if "deploy" in s.name or "staging" in s.name)
    assert sk.steps[0].symbol == "bash:git status" and not sk.steps[0].required and 0.7 < sk.steps[0].presence < 0.99
    assert sk.steps[1].required
    assert sk.loose_support > sk.support                      # runs that miss one step still count as the procedure


def test_script_is_valid_bash_and_declares_its_parameters(analysis):
    for sk in analysis.skills:
        sh = sk.files["scripts/steps.sh"]
        assert sh.startswith("#!/usr/bin/env bash") and "set -euo pipefail" in sh
        for p in sk.params:
            if any(p.name in s.params for s in sk.steps if s.kind == "command"):
                assert f': "${{{p.name.upper()}:?' in sh
    bash = shutil.which("bash")
    if bash:
        for sk in analysis.skills:
            r = subprocess.run([bash, "-n"], input=sk.files["scripts/steps.sh"], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr


def test_trigger_file_lists_positives_and_negatives(analysis):
    for sk in analysis.skills:
        t = json.loads(sk.files["tests/triggers.json"])
        assert t["skill"] == sk.name and t["should_trigger"] and t["should_not_trigger"]
        assert not set(t["should_trigger"]) & set(t["should_not_trigger"])


def test_names_come_from_what_users_asked(analysis):
    joined = " ".join(s.name for s in analysis.skills)
    assert "staging" in joined and "test" in joined or "fail" in joined
    assert not any(r in joined for r in ("claude", "anthropic"))


def test_lint_catches_bad_skills(analysis):
    sk = analysis.skills[0]
    old = (sk.name, sk.description)
    try:
        sk.name = "Bad Name!"
        assert any("name must be" in x for x in lint(sk))
        sk.name = "claude-helper"
        assert any("reserved" in x for x in lint(sk))
        sk.name, sk.description = "ok-name", ""
        assert any("description" in x for x in lint(sk))
        sk.description = "x" * 2000
        assert any("1024" in x for x in lint(sk))
    finally:
        sk.name, sk.description = old


def test_write_skills_creates_the_folder_layout(analysis, tmp_path):
    files = write_skills(analysis, tmp_path)
    assert len(files) == 12
    for sk in analysis.skills:
        assert (tmp_path / sk.name / "SKILL.md").read_text(encoding="utf-8") == sk.files["SKILL.md"]


def test_step_labels():
    assert step_label("bash:git status") == "git status" and step_label("read:test") == "Read a test file" and step_label("search") == "Search the code"


# ---------------------------------------------------------------------------- the offline chooser
def test_question_gate():
    assert is_question("Why did the deploy fail?") and is_question("Explain how staging works") and is_question("What is the URL?")
    assert not is_question("Deploy payments to staging") and not is_question("Can you deploy payments to staging?") and not is_question("The tests are failing, can you fix them?")


def test_selector_picks_the_right_skill_and_abstains(analysis):
    sel = analysis.selector
    assert sel.choose("Deploy checkout to staging") == next(s.name for s in analysis.skills if "staging" in s.name)
    assert sel.choose("Explain how the deploy pipeline works") is None                # a question
    assert sel.choose("Write a poem about autumn") is None                            # nothing in common
    d = sel.decide("Deploy checkout to staging")
    assert d.chosen and d.margin >= sel.margin and set(d.scores) == {s.name for s in analysis.skills}


def test_threshold_is_calibrated_from_training_requests_only(analysis):
    assert 0.2 <= analysis.selector.threshold <= 0.7
    sel = T.Selector(analysis.skills, [s.intent for s in analysis.sessions])
    thr = sel.calibrate({s.name: s.intents for s in analysis.skills}, ["Explain what this repo does", "Summarise this PDF report"])
    assert thr == sel.threshold and 0.2 <= thr <= 0.7


class Fixed:
    name = "fixed"

    def __init__(self, answers):
        self.answers = answers

    def choose(self, prompt):
        return self.answers.get(prompt)


def test_evaluate_computes_precision_recall_and_confusion():
    prompts = [{"prompt": "a1", "label": "A"}, {"prompt": "a2", "label": "A"}, {"prompt": "a3", "label": "A"}, {"prompt": "b1", "label": "B"}, {"prompt": "n1", "label": "none"},
               {"prompt": "n2", "label": "none"}]
    ch = Fixed({"a1": "A", "a2": "A", "a3": None, "b1": "A", "n1": None, "n2": "B"})
    r = evaluate(ch, prompts, ["A", "B"])
    assert r["per_skill"]["A"] == {"tp": 2, "fp": 1, "fn": 1, "n": 3, "precision": pytest.approx(2 / 3), "recall": pytest.approx(2 / 3), "f1": pytest.approx(2 / 3)}
    assert r["per_skill"]["B"]["tp"] == 0 and r["per_skill"]["B"]["fp"] == 1 and r["per_skill"]["B"]["recall"] == 0
    assert r["accuracy"] == pytest.approx(0.5)
    assert r["confusion"]["A"] == {"A": 2, "B": 0, "none": 1} and r["confusion"]["none"] == {"A": 0, "B": 1, "none": 1}
    assert r["no_skill_correct"] == 1 and r["no_skill_total"] == 2 and len(r["misses"]) == 3


# ---------------------------------------------------------------------------- a real model (fake client, never billed)
class _Resp:
    def __init__(self, text):
        self._t = text

    def to_dict(self):
        return {"content": [{"type": "text", "text": self._t}]}


class FakeClient:
    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=lambda **kw: self._go("beta", kw)))
        self.messages = types.SimpleNamespace(create=lambda **kw: self._go("plain", kw))

    def _go(self, kind, kw):
        self.calls.append((kind, kw))
        return _Resp(self.reply(kw["messages"][0]["content"]) if callable(self.reply) else self.reply)


def test_claude_selector_parses_names_and_none(analysis):
    name = analysis.skills[0].name
    cs = ClaudeSelector(analysis.skills, "claude-opus-5-5", FakeClient(f"{name}"))
    assert cs.choose("anything") == name
    assert ClaudeSelector(analysis.skills, "claude-opus-5-5", FakeClient("NONE")).choose("x") is None
    assert ClaudeSelector(analysis.skills, "claude-opus-5-5", FakeClient("I would use some-other-thing")).choose("x") is None


def test_claude_selector_call_shape(analysis):
    fake = FakeClient("NONE")
    ClaudeSelector(analysis.skills, "claude-opus-5-5", fake).choose("hello")
    kind, kw = fake.calls[0]
    assert kind == "beta" and kw["fallbacks"] == "default" and kw["output_config"] == {"effort": "low"} and "tool_choice" not in kw
    assert all(s.name in kw["messages"][0]["content"] for s in analysis.skills) and "Request: hello" in kw["messages"][0]["content"]
    ClaudeSelector(analysis.skills, "claude-haiku-5-5", fake).choose("hello")
    assert fake.calls[1][0] == "plain"


def test_claude_errors_become_runtime_errors(analysis):
    req = httpx.Request("POST", "http://x")

    class Boom:
        def __init__(self, exc):
            def create(**kw):
                raise exc
            self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))

    with pytest.raises(RuntimeError, match="rate limit"):
        ClaudeSelector(analysis.skills, "claude-opus-5-5", Boom(anthropic.RateLimitError("slow", response=httpx.Response(429, request=req), body=None))).choose("x")
    with pytest.raises(RuntimeError, match="could not reach"):
        ClaudeSelector(analysis.skills, "claude-opus-5-5", Boom(anthropic.APIConnectionError(request=req))).choose("x")


def test_whole_harness_runs_with_a_fake_model(analysis):
    right = {r["prompt"]: r["label"] for r in analysis.trigger["rows"]}
    cs = ClaudeSelector(analysis.skills, "claude-opus-5-5", FakeClient(lambda content: right.get(content.rsplit("Request: ", 1)[1], "none")))
    r = evaluate(cs, [{"prompt": p, "label": l} for p, l in right.items()], [s.name for s in analysis.skills])
    assert r["accuracy"] == 1.0 and r["billed"] is True


def test_claude_availability_follows_the_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("SKILLSMITH_DISABLE_CLAUDE", "1")
    assert not T.claude_available()
    monkeypatch.delenv("SKILLSMITH_DISABLE_CLAUDE")
    assert T.claude_available()
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert not T.claude_available()
