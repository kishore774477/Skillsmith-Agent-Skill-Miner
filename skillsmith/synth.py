"""Sample agent transcripts with *planted* procedures, so mining can be scored against a known truth.

The default set is 40 sessions: four procedures that recur (deploy to staging 10x, fix a failing test 9x, add an API endpoint 8x,
bump a dependency 7x), one that is too rare to be a skill (rotate a secret, 2x) and four one-off tasks. Every run of a procedure
has its own parameters (service, module, package...), a differently phrased request, optional steps, retries, skipped steps,
swapped neighbours and inserted noise (an extra file read, a ``git log``, a ``grep``).

Requests are drawn from a *training* phrasing pool; ``heldout()`` draws from a different pool, plus near-miss prompts that
mention the same words without asking for the procedure. The generator and the miner were written by the same author: it is a
controlled test, not evidence about real logs (the README says what happens on real ones).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SERVICES = ["payments", "checkout", "auth", "search", "billing", "inventory", "notifications", "gateway", "orders", "profiles"]
MODULES = ["invoice", "cart", "session", "ledger", "catalog", "webhook", "quota", "export", "mailer", "router"]
ENDPOINTS = ["refunds", "coupons", "exports", "devices", "invites", "reports", "tags", "audit-log"]
PACKAGES = [("requests", "2.32.4"), ("pydantic", "2.9.1"), ("fastapi", "0.115.2"), ("sqlalchemy", "2.0.36"), ("httpx", "0.27.2"), ("uvicorn", "0.32.0"),
            ("pytest", "8.3.3"), ("redis", "5.2.0")]
NOISE = [("Read", lambda r, p: {"file_path": f"src/{r.choice(MODULES)}.py"}, "ok"), ("Grep", lambda r, p: {"pattern": r.choice(["TODO", "def main", "import os", "logger"])}, "3 matches"),
         ("Bash", lambda r, p: {"command": r.choice(["git log --oneline -5", "ls -la", "git branch --show-current"])}, "ok")]


def _fx(passed=12):
    return f"{passed} passed in 1.8s"


# Each step: (tool, input builder(params), result builder(params, rng) -> (ok, output), probability of occurring)
PROCEDURES = {
    "deploy-to-staging": {
        "vars": lambda r: {"service": r.choice(SERVICES), "tag": f"v{r.randint(1, 3)}.{r.randint(0, 12)}.{r.randint(0, 9)}"},
        "train": ["Deploy the {service} service to staging", "Ship {service} to staging please", "Can you deploy {service} to the staging cluster?", "Push the latest {service} build to staging",
                  "Release {service} to staging and make sure it is healthy", "Get {service} onto staging", "Please deploy {service} to staging, tag {tag}",
                  "I need {service} deployed to staging today"],
        "test": ["Roll {service} out to the staging environment", "Time to deploy {service} on staging again", "put {service} on staging",
                 "Deploy {service} to staging and check the health endpoint", "Can we get a staging deploy of {service}?", "staging deploy for {service} please",
                 "Please push {service} to staging", "Could you ship the {service} service to staging?", "Release the new {service} build to staging", "Deploy {service} to staging"],
        "steps": [
            ("Bash", lambda p: {"command": "git status --short"}, lambda p, r: (True, "M services/%s/app.py" % p["service"]), 0.85),
            ("Bash", lambda p: {"command": f"pytest tests/test_{p['service']}.py -q"}, lambda p, r: (True, _fx(r.randint(8, 40))), 1.0),
            ("Bash", lambda p: {"command": f"docker build -t registry.internal/{p['service']}:{p['tag']} services/{p['service']}"}, lambda p, r: (True, "Successfully built"), 1.0),
            ("Bash", lambda p: {"command": f"docker push registry.internal/{p['service']}:{p['tag']}"}, lambda p, r: (True, "pushed"), 1.0),
            ("Bash", lambda p: {"command": f"kubectl set image deployment/{p['service']} {p['service']}=registry.internal/{p['service']}:{p['tag']} -n staging"}, lambda p, r: (True, "image updated"), 1.0),
            ("Bash", lambda p: {"command": f"kubectl rollout status deployment/{p['service']} -n staging"}, lambda p, r: (True, "successfully rolled out"), 1.0),
            ("Bash", lambda p: {"command": f"curl -fsS https://{p['service']}.staging.internal/health"}, lambda p, r: (True, '{"status":"ok"}'), 0.95),
        ],
    },
    "fix-failing-test": {
        "vars": lambda r: {"module": r.choice(MODULES)},
        "train": ["The {module} tests are failing, can you fix them?", "test_{module} is red, please fix it", "Fix the failing test in {module}", "CI is failing on the {module} tests",
                  "Something broke in {module}, tests fail", "Can you make the {module} tests pass again?", "tests/test_{module}.py fails, take a look", "Debug the failing {module} test"],
        "test": ["The {module} suite is broken, please repair it", "Why does test_{module} fail? Fix it", "{module} tests are red again", "Please get the {module} tests green",
                 "pytest fails for {module}, can you fix the bug?", "Repair the failing {module} test", "A test in {module} broke after the last merge, fix it",
                 "Make test_{module} pass", "Our {module} test run is failing", "Fix the red {module} tests"],
        "steps": [
            ("Bash", lambda p: {"command": f"pytest tests/test_{p['module']}.py -x -q"}, lambda p, r: (False, "1 failed, 6 passed: AssertionError"), 1.0),
            ("Read", lambda p: {"file_path": f"tests/test_{p['module']}.py"}, lambda p, r: (True, "def test_..."), 1.0),
            ("Read", lambda p: {"file_path": f"src/{p['module']}.py"}, lambda p, r: (True, "def ..."), 1.0),
            ("Grep", lambda p: {"pattern": p["module"]}, lambda p, r: (True, "4 matches"), 0.5),
            ("Edit", lambda p: {"file_path": f"src/{p['module']}.py", "old_string": "x", "new_string": "y"}, lambda p, r: (True, "edited"), 1.0),
            ("Bash", lambda p: {"command": f"pytest tests/test_{p['module']}.py -q"}, lambda p, r: (True, _fx(7)), 1.0),
        ],
    },
    "add-api-endpoint": {
        "vars": lambda r: {"endpoint": r.choice(ENDPOINTS), "module": "routes"},
        "train": ["Add a /{endpoint} endpoint to the API", "Create a new {endpoint} route", "We need a GET /{endpoint} endpoint", "Add an endpoint for {endpoint}",
                  "Expose {endpoint} through the REST API", "Can you add the /{endpoint} route with a test?", "Implement /{endpoint} in the API", "New API endpoint please: {endpoint}"],
        "test": ["Please add a {endpoint} endpoint", "Build an API route for {endpoint}", "Add /{endpoint} to the service API", "I'd like a new endpoint, /{endpoint}",
                 "Add the {endpoint} API route and document it", "Create GET /{endpoint}", "Wire up a /{endpoint} endpoint", "Make an endpoint that returns {endpoint}",
                 "Add a REST endpoint for {endpoint}", "Add endpoint /{endpoint}"],
        "steps": [
            ("Grep", lambda p: {"pattern": "@router.get"}, lambda p, r: (True, "6 matches"), 1.0),
            ("Read", lambda p: {"file_path": "src/routes.py"}, lambda p, r: (True, "router = APIRouter()"), 1.0),
            ("Edit", lambda p: {"file_path": "src/routes.py", "old_string": "a", "new_string": f"@router.get('/{p['endpoint']}')"}, lambda p, r: (True, "edited"), 1.0),
            ("Edit", lambda p: {"file_path": "tests/test_routes.py", "old_string": "a", "new_string": f"def test_{p['endpoint'].replace('-', '_')}(): ..."}, lambda p, r: (True, "edited"), 1.0),
            ("Bash", lambda p: {"command": "pytest tests/test_routes.py -q"}, lambda p, r: (True, _fx(r.randint(10, 20))), 1.0),
            ("Edit", lambda p: {"file_path": "docs/api.md", "old_string": "a", "new_string": f"### GET /{p['endpoint']}"}, lambda p, r: (True, "edited"), 0.9),
        ],
    },
    "bump-dependency": {
        "vars": lambda r: dict(zip(("package", "version"), r.choice(PACKAGES))),
        "train": ["Bump {package} to {version}", "Update {package} to the latest version", "Upgrade the {package} dependency", "Please bump {package}, there is a new release",
                  "Can you update {package} to {version}?", "Dependency bump: {package} {version}", "{package} is outdated, upgrade it"],
        "test": ["Upgrade {package} to version {version}", "Please update the {package} package", "Bring {package} up to date", "Time to bump {package} again",
                 "Update our {package} dependency to {version}", "Move {package} to its newest release", "bump {package}", "Can we upgrade {package}?", "Refresh the {package} pin", "Raise {package} to {version}"],
        "steps": [
            ("Bash", lambda p: {"command": "pip list --outdated"}, lambda p, r: (True, "%s 1.0 -> latest" % p["package"]), 1.0),
            ("Read", lambda p: {"file_path": "requirements.txt"}, lambda p, r: (True, "%s==1.0" % p["package"]), 1.0),
            ("Edit", lambda p: {"file_path": "requirements.txt", "old_string": f"{p['package']}==1.0", "new_string": f"{p['package']}=={p['version']}"}, lambda p, r: (True, "edited"), 1.0),
            ("Bash", lambda p: {"command": "pip install -r requirements.txt"}, lambda p, r: (True, "Successfully installed"), 1.0),
            ("Bash", lambda p: {"command": "pytest -q"}, lambda p, r: (True, _fx(r.randint(30, 90))), 1.0),
            ("Bash", lambda p: {"command": f'git commit -am "chore: bump {p["package"]} to {p["version"]}"'}, lambda p, r: (True, "1 file changed"), 1.0),
        ],
    },
    "rotate-secret": {
        "vars": lambda r: {"service": r.choice(SERVICES)},
        "train": ["Rotate the {service} API secret", "The {service} key leaked, rotate it"],
        "test": ["Please rotate the secret for {service}", "Rotate {service} credentials"],
        "steps": [
            ("Bash", lambda p: {"command": f"aws secretsmanager rotate-secret --secret-id {p['service']}/api"}, lambda p, r: (True, "rotated"), 1.0),
            ("Bash", lambda p: {"command": f"kubectl rollout restart deployment/{p['service']}"}, lambda p, r: (True, "restarted"), 1.0),
            ("Bash", lambda p: {"command": f"curl -fsS https://{p['service']}.internal/health"}, lambda p, r: (True, '{"status":"ok"}'), 1.0),
        ],
    },
}

ONE_OFFS = [
    ("Explain what this repo does", [("Read", {"file_path": "README.md"}), ("Read", {"file_path": "src/main.py"}), ("Grep", {"pattern": "def main"})]),
    ("Rename the variable tmp to buffer in the exporter", [("Grep", {"pattern": "tmp"}), ("Edit", {"file_path": "src/export.py", "old_string": "tmp", "new_string": "buffer"}), ("Bash", {"command": "black src/export.py"})]),
    ("Write me a SQL query for last week's signups", [("Read", {"file_path": "docs/schema.md"}), ("Bash", {"command": "psql -c 'select 1'"}), ("Write", {"file_path": "queries/signups.sql", "content": "select"})]),
    ("What changed in the last release?", [("Bash", {"command": "git log --oneline -20"}), ("Bash", {"command": "git diff v1.2.0..v1.3.0 --stat"}), ("Read", {"file_path": "CHANGELOG.md"})]),
    ("Summarise this PDF report", [("Read", {"file_path": "reports/q3.pdf"}), ("Write", {"file_path": "notes/q3-summary.md", "content": "..."})]),
    ("Why is the build slow?", [("Bash", {"command": "docker history app:latest"}), ("Read", {"file_path": "Dockerfile"}), ("Grep", {"pattern": "RUN"})]),
]

NEAR_MISS = [
    "Explain how the staging deploy pipeline works", "Why did the payments deploy fail last night?", "What is the staging URL for checkout?", "Who owns the staging cluster?",
    "Show me the test coverage for the cart module", "Which tests are slow in the ledger module?", "What does the /health endpoint return?", "Document the existing endpoints in the API",
    "What is the latest version of requests?", "Which dependencies are pinned in requirements.txt?", "Explain how the secret rotation policy works", "Summarise the last release notes",
    "Why does the CI pipeline take so long?", "Draft release notes for the next version", "Write a regex that validates email addresses", "Which services run on the staging cluster?",
]


def _session(rng: random.Random, sid: str, proc: str, noise: float, pool: str = "train", label: bool = True) -> list[dict]:
    spec = PROCEDURES[proc]
    p = spec["vars"](rng)
    intent = rng.choice(spec[pool]).format(**p)
    ev = [{"session": sid, "type": "user", "text": intent}]
    steps = [s for s in spec["steps"] if rng.random() < s[3]]
    if rng.random() < 0.03 and len(steps) > 4:
        steps.pop(rng.randrange(len(steps)))                                     # a step silently skipped
    if rng.random() < 0.08 * (1 + noise) and len(steps) > 3:
        i = rng.randrange(len(steps) - 1)
        steps[i], steps[i + 1] = steps[i + 1], steps[i]                          # two neighbours swapped
    n = 0
    seq: list[tuple[str, dict, bool, str]] = []
    for tool, inp, res, _ in steps:
        while rng.random() < noise:
            nt, nb, nout = rng.choice(NOISE)
            seq.append((nt, nb(rng, p), True, nout))
        ok, out = res(p, rng)
        if tool == "Bash" and "pytest" in inp(p)["command"] and ok and rng.random() < 0.08:
            seq.append((tool, inp(p), False, "1 failed"))                        # a flaky first try, then the retry
        seq.append((tool, inp(p), ok, out))
    for tool, inp, ok, out in seq:
        n += 1
        ev.append({"session": sid, "type": "tool_use", "id": f"{sid}-t{n}", "name": tool, "input": inp})
        ev.append({"session": sid, "type": "tool_result", "id": f"{sid}-t{n}", "ok": ok, "output": out})
    if label:
        ev.append({"session": sid, "type": "meta", "label": proc})
    return ev


def _one_off(rng: random.Random, sid: str) -> list[dict]:
    intent, steps = rng.choice(ONE_OFFS)
    ev = [{"session": sid, "type": "user", "text": intent}]
    for n, (tool, inp) in enumerate(steps, 1):
        ev.append({"session": sid, "type": "tool_use", "id": f"{sid}-t{n}", "name": tool, "input": inp})
        ev.append({"session": sid, "type": "tool_result", "id": f"{sid}-t{n}", "ok": True, "output": "ok"})
    ev.append({"session": sid, "type": "meta", "label": "one-off"})
    return ev


MIX = {"deploy-to-staging": 10, "fix-failing-test": 9, "add-api-endpoint": 8, "bump-dependency": 7, "rotate-secret": 2}


def generate(n: int = 40, seed: int = 42, noise: float = 0.12, mix: dict | None = None) -> list[dict]:
    """``n`` sessions as native-format events. The mix is scaled to ``n``; whatever is left over is one-off work."""
    rng = random.Random(seed)
    mix = mix or MIX
    base = 40
    plan: list[str] = []
    for proc, k in mix.items():
        plan += [proc] * max(1, round(k * n / base)) if k * n / base > 0.5 else []
    plan = plan[:n]
    plan += ["one-off"] * (n - len(plan))
    rng.shuffle(plan)
    events: list[dict] = []
    for i, proc in enumerate(plan, 1):
        sid = f"s{i:02d}"
        events += _one_off(rng, sid) if proc == "one-off" else _session(rng, sid, proc, noise)
    return events


def write_jsonl(events: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return path


def heldout(seed: int = 99, per_skill: int = 10) -> list[dict]:
    """Prompts nobody mined: ``per_skill`` for each of the four recurring procedures, phrased from the held-out pool, plus near-misses,
    one-offs and requests for the rare procedure (all of which should trigger *no* skill)."""
    rng = random.Random(seed)
    out = []
    for proc in ("deploy-to-staging", "fix-failing-test", "add-api-endpoint", "bump-dependency"):
        spec = PROCEDURES[proc]
        phrases = list(spec["test"])
        rng.shuffle(phrases)
        for k in range(per_skill):
            p = spec["vars"](rng)
            out.append({"prompt": phrases[k % len(phrases)].format(**p), "label": proc})
    for ph in NEAR_MISS:
        out.append({"prompt": ph, "label": "none", "kind": "near-miss"})
    for proc in ("rotate-secret",):
        for ph in PROCEDURES[proc]["test"]:
            out.append({"prompt": ph.format(**PROCEDURES[proc]["vars"](rng)), "label": "none", "kind": "rare procedure"})
    return out


def truth() -> dict[str, list[str]]:
    """The symbol sequence of each planted procedure (steps that always happen), for scoring what the miner recovers."""
    from .transcripts import abstract_call
    out = {}
    for proc, spec in PROCEDURES.items():
        rng = random.Random(0)
        p = spec["vars"](rng)
        syms: list[str] = []
        for tool, inp, _, prob in spec["steps"]:
            if prob < 0.8:
                continue
            for s, _, _ in abstract_call(tool, inp(p)):
                if not syms or syms[-1] != s:
                    syms.append(s)
        out[proc] = syms
    return out
