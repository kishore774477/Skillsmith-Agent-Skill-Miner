# Skillsmith: Agent Skills mined from what agents actually do

Agent Skills (a `SKILL.md` with instructions, scripts and a description that tells the model when to use it) are how teams package
procedures for agents. Almost all of them are **written by hand**, from what someone remembers about how the work goes.

**Skillsmith goes the other way.** It reads agent session logs, finds the procedures the agent keeps repeating, and writes them up as
skill packages: the steps, the parameters that changed between runs, a script, a trigger test, and a description built from how people
actually asked. Then it checks whether the right skill would be picked.

```
 session logs (Claude Code .jsonl, or a simple native format)
        │  one episode per user request; every tool call becomes an abstract action
        │  Bash "git commit -m x" -> bash:git commit      Read tests/test_a.py -> read:test      retries fold into one step
        ▼
 mine   PrefixSpan over the action sequences, with a gap limit (a stray file read does not break a procedure)
        │  support counted in sessions · closed patterns only · scored by support × information × cohesion
        ▼
 select informative, non-overlapping patterns   (drops generic motifs, two-command loops, and "another view" of a chosen skill)
        ▼
 write  parameters (what varied between runs) · optional steps · SKILL.md · scripts/steps.sh · tests/triggers.json · lint
        ▼
 test   would a model pick this skill for prompts that were NOT used to build it, and no skill when none applies?
```

## What makes it different

| Idea | What it does | Hand-written skill catalogs |
|---|---|---|
| **Discovers, does not author** | Mines repeated procedures from behaviour. Nobody has to notice that "deploy to staging" is a procedure. | Someone writes it down, if they notice. |
| **Tolerates messy runs** | Gap-limited PrefixSpan counts a procedure even when runs have retries, an extra `git log`, a swapped pair of steps or one skipped step. Steps that are sometimes skipped are marked *optional (in 89% of runs)*. | A skill is the author's idealised version. |
| **Finds the parameters** | Compares the literal commands and paths across runs; what differs becomes a parameter, and values that vary together share one name (`${SERVICE}` appears in the test path, the image name and the health URL; `v1.4.2` is one value, not three). | Parameters are guessed or left as prose. |
| **Describes the skill in users' words** | Name, key words and example requests come from the terms that are frequent in the runs' requests and rare elsewhere. | Descriptions are written from the author's vocabulary, not the users'. |
| **A trigger harness** | Scores each skill on held-out prompts: found, missed, false triggers, precision, recall, a confusion matrix, and the exact misses. Includes near-miss prompts that share words but should not trigger. | Skills are rarely tested for being *picked*, only for working. |
| **Scored against a known truth** | The sample transcripts have procedures planted in them, so recovery, spurious skills and step-level F1 are measured, along with how it degrades with noise and with fewer sessions. | Nothing to measure against. |
| **Session X-ray** | Every session as a strip of steps; the steps a skill explains are underlined in the skill's colour, so you see what it covers and what it leaves out. | |

## See it work (no API key needed)

On first start Skillsmith generates **40 sample sessions** (266 tool calls) with four recurring procedures planted in them (deploy to staging 10×, fix a failing test 9×, add an API endpoint 8×,
bump a dependency 7×), one that is too rare to be a skill (rotate a secret, 2×) and four one-off tasks. Every run has its own parameters, differently phrased requests, retries, skipped and swapped steps, and inserted noise.

* 185 frequent patterns → 36 closed → **4 skills**, found in 0.03 s. 29 of the 40 sessions contain one; 70% of all steps lie inside a skill.
* **All 4 planted procedures recovered, 0 spurious, mean step F1 0.98.** The rare one is correctly *not* mined (support 2 < 5).
* Parameters found: `service` and `version` for the deploy skill (the image name reads `registry.internal/${SERVICE}:${VERSION}`), `target` and `version` for the dependency bump.

Held-out trigger test (58 prompts never used to build the skills: 40 positives phrased from a different pool, 16 near-misses such as "Explain how the staging deploy pipeline works", 2 requests for the rare procedure):

| Skill | Found | Precision | Recall |
|---|---:|---:|---:|
| deploy-staging | 8 / 10 | 89% | 80% |
| implement-api | 7 / 10 | 78% | 70% |
| update-version | 6 / 10 | 75% | 60% |
| tests-failing | 6 / 10 | 75% | 60% |
| *no-skill prompts left alone* | 11 / 18 | | |

**Overall accuracy 66%.** The plan for this project said "deploy-to-staging triggers correctly 9/10"; on this data it is 8/10. Over 20 different generated sets the offline chooser's accuracy averages **70% (range 53% to 83%)**,
and deploy recall is 0.6 to 1.0 (mostly 0.8 to 0.9).

### What those numbers do and do not say

* **The sample data is synthetic and the procedures were planted by the same person who wrote the miner.** Recovery of 4/4 shows the machinery works on clean-ish repeated procedures; it says little about how often real agents repeat themselves.
* **The trigger score comes from a deliberately plain lexical chooser** (how much of the request's informative vocabulary a description covers, with a threshold set from training requests only, and a rule that questions such as "Why…" and "Explain…" are not requests to run a procedure).
  It cannot understand synonyms: its misses are "put orders on staging", "Roll search out to the staging environment", "session tests are red again", "Refresh the fastapi pin", words the training requests never used. A model reading the descriptions should do better. The *Claude* option in the Trigger lab runs the same prompts through a real model
  (one billed call each); **it was not run for this README, no number above comes from a real model, and it is not exercised against the live API in the tests** (only against a fake client).
* **Two failure modes were found only by running many generator seeds**, and fixed: one procedure becoming two overlapping skills, and a generic "read, edit, pytest" motif shared by two procedures being promoted to a skill of its own. Spurious skills fell from 0.35 to 0.10 per set. Regression tests cover both.
* **Robustness (6 generated sets per point):** all four procedures are found from 16 sessions up (83% at 12; at 8 sessions nothing reaches the support threshold). It is robust to inserted noise up to about 30% of steps, then degrades: at 45% noise 92% are recovered but 2 spurious skills appear per set, at 60% only 58%, at 80% none.
  Even with no noise it is not 1.0 every time (96%): a 7-run procedure can fall below the support threshold of 5 when a few runs skip or swap a step.

### On real logs (the honest part)

I ran it on the 69 usable episodes in my own Claude Code logs from one machine (a long run of building different projects). **It found two patterns, and neither is a skill worth shipping**: generic motifs such as `node > cat > node > grep > node` and `grep > read a file > sed`.
Real sessions are about many different tasks, most requests occur once, and 69 episodes is small. What helped: ignoring heredocs, shell plumbing and loops over two commands; what remains is a human reviewing the drafts. The first real-log run also exposed three parser bugs (heredoc bodies parsed as commands, Windows paths over 260 characters, a skipped character after `;`),
all now fixed and covered by tests. Expect useful skills only from **many sessions of the same kind of work** (a team's CI agent, a support agent), and treat the output as drafts: a skill describes what the agent *did*, and a repeated mistake would be mined as happily as a good habit.

## Run it

```powershell
start.bat                        # creates .venv, installs, opens http://127.0.0.1:8150
# or
python -m venv .venv ; .venv\Scripts\pip install -r requirements.txt ; .venv\Scripts\python run.py
```

Dashboard tabs: **Skills** (cards, SKILL.md / script / trigger file / parameters / the runs behind each skill, zip download), **Sessions** (the X-ray), **Mining** (live sliders for minimum sessions, gap and length; every closed pattern with the reason it was or was not selected; the robustness curves),
**Trigger lab** (type a request and see each skill's score; the held-out evaluation; the real-model check), **Import** (your own Claude Code logs or pasted JSONL), **How it works**.

```powershell
python -m skillsmith mine                                    # the skills found in the sample sessions, scored against the planted truth
python -m skillsmith eval                                    # trigger evaluation on held-out prompts
python -m skillsmith generate out\skills                     # write SKILL.md packages to a folder
python -m skillsmith --transcripts "$HOME\.claude\projects" mine      # your own logs (25% held out for the trigger test)
python examples\mine_your_logs.py                            # the library in 25 lines
```

```python
from skillsmith import load_path, analyze, write_skills
sessions = load_path(r"C:\Users\you\.claude\projects")       # a file or a folder; unreadable files are skipped
a = analyze(sessions, holdout=0.25)                          # mine on 75%, test triggers on 25%
for sk in a.skills:
    print(sk.name, sk.loose_support, "sessions", [s.label for s in sk.steps])
write_skills(a, "out/skills")                                # out/skills/<name>/SKILL.md, scripts/steps.sh, tests/triggers.json
```

Native log format (one JSON object per line): `{"session","type":"user","text"}`, `{"session","type":"tool_use","id","name","input"}`, `{"session","type":"tool_result","id","ok","output"}`, and optionally `{"session","type":"meta","label"}` (used only to score the miner, never by it).

| HTTP | |
|---|---|
| `GET /api/meta` `/api/skills` `/api/skill/{name}` `/api/sessions` `/api/session/{id}` `/api/patterns` | what was mined, with the files of each skill and the runs behind it |
| `POST /api/mine` | `{min_support, max_gap, min_len, holdout}` → re-mine with other settings |
| `GET /api/skill/{name}/zip` `/api/export.zip` · `POST /api/export` | download skills, or write them under the data folder |
| `POST /api/trigger` · `GET /api/trigger_eval` · `GET /api/recovery` · `GET /api/sweeps` | choose a skill for a prompt; the held-out evaluation; recovery against the planted truth; the robustness curves |
| `POST /api/eval_claude` | the same trigger test with a real model (needs `ANTHROPIC_API_KEY`; billed) |
| `POST /api/import` · `POST /api/reset` | mine your own logs (path or pasted text); back to the samples |

Configure with `SKILLSMITH_PORT`, `SKILLSMITH_TRANSCRIPTS`, `SKILLSMITH_DISABLE_CLAUDE=1` (see `.env.example`). Logs are read locally; nothing is uploaded.

## Tests

```powershell
.venv\Scripts\python -m pytest -q        # 119 tests, ~17 s, no network, no API key
```

They check, among other things: shell abstraction (chains, quotes, heredocs, wrappers, the splitter regression); both log formats and episode splitting; PrefixSpan equals a brute-force oracle with and without gaps; support is counted in sessions; closed-pattern and selection rules (with a reason recorded for every pattern);
template and parameter inference (a version number is one value, a dominant value is a constant); the generated SKILL.md parses, lints, and its script passes `bash -n`; the held-out prompts are disjoint from the training requests; recovery on the sample data and across seeds; the trigger metrics arithmetic; the real-model path against a fake client (beta fallbacks for opus, plain calls otherwise, error mapping); the API, downloads, import and the CLI.

## Limitations

* The miner sees *abstract actions*, so two procedures that use the same tools in the same order are one pattern, and a procedure whose steps are all generic (read, edit, search) is invisible by design.
* Parameters come from commands, paths and edited text. A value that appears only in the user's request and nowhere in the tool calls is not found.
* Skill names are heuristic (`deploy-staging`, `update-version`): rename them before you ship.
* Token savings are estimates from the logged calls (about 80 tokens per skill call vs the replaced calls); on the sample data the calls are short, so they are small (0 to 60 tokens per run). Real tool outputs are longer.
* Scripts are generated from observed commands and are meant to be read before they are run.
