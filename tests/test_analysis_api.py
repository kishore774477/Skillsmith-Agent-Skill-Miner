import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from skillsmith import analyze, synth
from skillsmith import evaluate as ev
from skillsmith import server
from skillsmith.analysis import split
from skillsmith.cli import main
from skillsmith.transcripts import parse_native


# ---------------------------------------------------------------------------- the generator
def test_generator_is_deterministic_and_has_the_planted_mix(events, sessions):
    assert synth.generate() == events
    assert synth.generate(seed=1) != events
    from collections import Counter
    c = Counter(s.label for s in sessions)
    assert c == {"deploy-to-staging": 10, "fix-failing-test": 9, "add-api-endpoint": 8, "bump-dependency": 7, "rotate-secret": 2, "one-off": 4}


def test_generator_scales_and_labels_are_not_in_the_mined_sequences(sessions):
    small = parse_native(json.dumps(e) for e in synth.generate(20, 3))
    assert len(small) == 20
    assert all("deploy-to-staging" not in " ".join(s.symbols()) for s in sessions)         # labels live on the session, never in the symbols


def test_truth_lists_the_core_steps_of_each_procedure():
    t = synth.truth()
    assert t["deploy-to-staging"][-3:] == ["bash:kubectl set", "bash:kubectl rollout", "bash:curl"]
    assert t["fix-failing-test"] == ["bash:pytest", "read:test", "read:source", "edit:source", "bash:pytest"]


# ---------------------------------------------------------------------------- held-out data really is held out
def test_heldout_prompts_do_not_appear_in_the_training_requests(sessions):
    train = {s.intent.strip().lower() for s in sessions}
    held = synth.heldout()
    clash = [h["prompt"] for h in held if h["prompt"].strip().lower() in train]
    assert clash == []


def test_heldout_composition():
    held = synth.heldout()
    assert sum(1 for h in held if h["label"] == "deploy-to-staging") == 10
    assert sum(1 for h in held if h["label"] == "none") == len(synth.NEAR_MISS) + 2 == 18
    assert {h.get("kind") for h in held if h["label"] == "none"} == {"near-miss", "rare procedure"}


def test_training_and_heldout_phrase_pools_differ():
    for spec in synth.PROCEDURES.values():
        assert not set(spec["train"]) & set(spec["test"])


# ---------------------------------------------------------------------------- end to end on the sample data
def test_planted_procedures_are_all_recovered(analysis):
    r = analysis.recovery
    assert r["recovered"] == r["discoverable"] and len(r["recovered"]) == 4
    assert r["spurious"] == 0 and r["mean_step_f1"] >= 0.9
    assert "rotate-secret" not in r["discoverable"]                  # 2 runs: below the support threshold, by design


def test_trigger_numbers_are_reported_as_measured_with_sane_floors(analysis):
    t = analysis.trigger
    assert t["n"] == 58 and t["unmined"] == 0
    assert t["accuracy"] > 0.5                                       # the offline chooser is a baseline, not a promise: this is a floor, not a target
    deploy = next(v for k, v in t["per_skill"].items() if "staging" in k)
    assert deploy["recall"] >= 0.7 and deploy["precision"] >= 0.7
    assert sum(v["tp"] for v in t["per_skill"].values()) > 20


def test_stats_are_consistent(analysis):
    s = analysis.stats
    assert s["sessions"] == 40 and s["mined"] == 40 and s["held_out"] == 0
    assert s["after_folding"] <= s["actions"] and 0 < s["step_coverage"] < 1 and s["sessions_with_skill"] <= 40


def test_skill_sessions_are_pure(analysis, sessions):
    for sk in analysis.skills:
        labels = {sessions[i].label for i in sk.sessions}
        assert len(labels) == 1


def test_match_map_points_at_real_positions(analysis):
    mm = analysis.match_map()
    assert mm
    by_id = {s.id: s for s in analysis.sessions}
    for sid, m in mm.items():
        seq = by_id[sid].symbols()
        sk = analysis.skill(m["skill"])
        assert [seq[p] for p in m["positions"]] == list(sk.pattern)


# ---------------------------------------------------------------------------- hold-out analysis on imported-style data
def test_split_is_deterministic_and_disjoint():
    tr, te = split(40, 0.25)
    assert set(tr).isdisjoint(te) and len(tr) + len(te) == 40 and len(te) == 10
    assert split(5, 0.25) == (list(range(5)), [])                      # too small to hold anything out


def test_behavioural_holdout_labels_by_pattern_not_by_ground_truth(sessions):
    a = analyze(sessions, holdout=0.25)
    assert a.test and a.trigger["n"] == len(a.test) and "held-out sessions" in a.trigger["source"]
    names = {s.name for s in a.skills}
    assert {r["label"] for r in a.trigger["rows"]} <= names | {"none"}
    assert not set(a.train) & set(a.test)


def test_no_skills_when_nothing_repeats():
    ss = parse_native(json.dumps(e) for e in synth.generate(12, 5, mix={"deploy-to-staging": 1}))
    assert analyze(ss, min_support=6).skills == []


# ---------------------------------------------------------------------------- recovery curves
def test_recovery_is_perfect_without_noise_and_collapses_with_a_lot(tmp_path):
    clean = ev.sweep("noise", [0.0], seeds=4)
    heavy = ev.sweep("noise", [0.8], seeds=4)
    assert clean["recovered"][0] >= 0.9           # not always 1.0: a 7-run procedure can fall under the support threshold of 5 when a few runs skip or swap a step
    assert heavy["recovered"][0] < 0.5 and heavy["spurious"][0] > clean["spurious"][0]


def test_more_sessions_recover_more_procedures():
    r = ev.sweep("sessions", [8, 40], seeds=4)
    assert r["recovered"][1] == 1.0 and (r["recovered"][0] is None or r["recovered"][0] < r["recovered"][1])


def test_step_f1():
    assert ev.step_f1(("a", "b", "c"), ["a", "b", "c"]) == 1.0
    assert ev.step_f1(("a", "x"), ["a", "b", "c"]) == pytest.approx(0.4)
    assert ev.step_f1((), ["a"]) == 0.0


# ---------------------------------------------------------------------------- API
@pytest.fixture()
def client():
    app = server.create_app(precompute=False)
    with TestClient(app) as c:
        yield c


def test_meta_skills_sessions_patterns(client):
    m = client.get("/api/meta").json()
    assert m["source"] == "demo" and m["has_truth"] and m["stats"]["skills"] == 4 and m["claude"] == []
    sk = client.get("/api/skills").json()
    assert len(sk) == 4 and "files" not in sk[0] and sk[0]["steps"]
    ss = client.get("/api/sessions").json()
    assert len(ss) == 40 and sum(1 for s in ss if s["match"]) == 29
    p = client.get("/api/patterns").json()
    assert p["closed"] == 36 and any(q["reason"] == "selected" for q in p["patterns"])


def test_skill_detail_session_detail_and_downloads(client):
    name = client.get("/api/skills").json()[0]["name"]
    d = client.get(f"/api/skill/{name}").json()
    assert d["files"]["SKILL.md"].startswith("---") and d["runs"] and d["values"]
    z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/skill/{name}/zip").content))
    assert set(z.namelist()) == {f"{name}/SKILL.md", f"{name}/scripts/steps.sh", f"{name}/tests/triggers.json"}
    allz = zipfile.ZipFile(io.BytesIO(client.get("/api/export.zip").content))
    assert len(allz.namelist()) == 12
    assert client.get("/api/skill/nope").status_code == 404 and client.get("/api/skill/nope/zip").status_code == 404
    s = client.get("/api/session/s01").json()
    assert s["actions"] and s["sequence"] and client.get("/api/session/zzz").status_code == 404


def test_export_writes_under_the_data_folder(client):
    r = client.post("/api/export").json()
    from pathlib import Path
    assert Path(r["folder"]).is_dir() and len(r["files"]) == 12 and str(server.DATA) in r["folder"]


def test_remining_with_other_parameters(client):
    r = client.post("/api/mine", json={"min_support": 3, "max_gap": 1, "min_len": 3}).json()
    assert r["params"]["min_support"] == 3 and r["params"]["max_gap"] == 1
    assert client.post("/api/mine", json={"min_support": 1}).status_code == 400
    assert client.post("/api/mine", json={"max_gap": 9}).status_code == 400
    assert client.post("/api/mine", json={"holdout": 0.9}).status_code == 400
    assert client.post("/api/mine", json={}).json()["params"]["min_support"] == 5


def test_trigger_endpoint(client):
    d = client.post("/api/trigger", json={"prompt": "Deploy checkout to staging"}).json()
    assert d["chosen"] and d["scores"][d["chosen"]] >= d["threshold"]
    assert client.post("/api/trigger", json={"prompt": "Explain how the deploy works"}).json()["chosen"] is None
    assert client.post("/api/trigger", json={"prompt": "  "}).status_code == 400
    ev_ = client.get("/api/trigger_eval").json()
    assert ev_["n"] == 58 and client.get("/api/recovery").json()["recovered"]


def test_claude_endpoint_refuses_without_a_key(client):
    assert client.post("/api/eval_claude", json={"model": "claude-opus-5-5"}).status_code == 400


def test_import_text_reset_and_errors(client, events):
    text = "\n".join(json.dumps(e) for e in events if e["session"] <= "s30")
    r = client.post("/api/import", json={"text": text})
    assert r.status_code == 200 and r.json()["stats"]["held_out"] > 0
    m = client.get("/api/meta").json()
    assert m["source"] == "pasted" and "held-out sessions" in m["heldout_source"]
    assert client.post("/api/import", json={}).status_code == 400
    assert client.post("/api/import", json={"text": '{"session":"a","type":"user","text":"hello"}'}).status_code == 400
    assert client.post("/api/import", json={"path": "C:/definitely/not/here"}).status_code == 400
    assert client.post("/api/reset").status_code == 200 and client.get("/api/meta").json()["source"] == "demo"


def test_import_a_file_path(client, tmp_path, events):
    f = tmp_path / "logs.jsonl"
    f.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    r = client.post("/api/import", json={"path": str(f)})
    assert r.status_code == 200 and r.json()["stats"]["sessions"] == 40
    client.post("/api/reset")


def test_dashboard_is_served(client):
    assert "Skillsmith" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200 and client.get("/static/style.css").status_code == 200


# ---------------------------------------------------------------------------- CLI
def test_cli_mine_eval_generate(capsys, tmp_path):
    main(["mine"])
    out = capsys.readouterr().out
    assert "4 skills" in out and "recovered 4 of 4" in out
    main(["eval"])
    out = capsys.readouterr().out
    assert "accuracy" in out and "precision" in out
    main(["generate", str(tmp_path / "skills")])
    assert len(list((tmp_path / "skills").rglob("SKILL.md"))) == 4


def test_cli_on_a_transcript_file(capsys, tmp_path, events):
    f = tmp_path / "t.jsonl"
    f.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    main(["--transcripts", str(f), "mine"])
    out = capsys.readouterr().out
    assert "40 sessions" in out
    with pytest.raises(SystemExit):
        bad = tmp_path / "bad.jsonl"
        bad.write_text("nothing", encoding="utf-8")
        main(["--transcripts", str(bad), "mine"])


# ---------------------------------------------------------------------------- regressions found by running many generator seeds
@pytest.mark.parametrize("seed", [2016, 2017])
def test_one_procedure_never_becomes_two_skills_and_shared_motifs_are_not_skills(seed):
    """Seed 2016 used to give two overlapping deploy skills; seed 2017 a deploy duplicate plus a generic 'read, edit, pytest' skill shared by two procedures."""
    from skillsmith.analysis import demo_analysis
    _, a = demo_analysis(seed=seed)
    top = [max(__import__("collections").Counter(a.sessions[a.train[i]].label for i in sk.sessions).items(), key=lambda kv: kv[1])[0] for sk in a.skills]
    assert sorted(top) == ["add-api-endpoint", "bump-dependency", "deploy-to-staging", "fix-failing-test"]
    assert a.recovery["spurious"] == 0
    reasons = {p.reason for p in a.result.patterns}
    assert any("already explained" in r or "another view" in r or "already inside" in r for r in reasons)


def test_trigger_accuracy_is_stable_enough_across_generator_seeds():
    from skillsmith.analysis import demo_analysis
    accs = [demo_analysis(seed=3000 + s)[1].trigger["accuracy"] for s in range(6)]
    assert min(accs) > 0.45 and sum(accs) / len(accs) > 0.55          # a floor for the offline baseline, not a claim about real models
