import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["SKILLSMITH_DISABLE_CLAUDE"] = "1"                                       # tests never reach a billed API
os.environ["SKILLSMITH_DATA"] = tempfile.mkdtemp(prefix="skillsmith-test-")         # and never write into the project's data folder

from skillsmith import synth                              # noqa: E402
from skillsmith.analysis import demo_analysis             # noqa: E402
from skillsmith.transcripts import parse_native           # noqa: E402


@pytest.fixture(scope="session")
def events():
    return synth.generate()


@pytest.fixture(scope="session")
def sessions(events):
    import json
    return parse_native(json.dumps(e) for e in events)


@pytest.fixture(scope="session")
def demo():
    return demo_analysis()


@pytest.fixture(scope="session")
def analysis(demo):
    return demo[1]
