"""Start Skillsmith:  python run.py   then open http://127.0.0.1:8150"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from dotenv import load_dotenv  # optional
    load_dotenv()
except ImportError:
    pass

import uvicorn

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    port = int(os.getenv("SKILLSMITH_PORT", "8150"))
    print(f"\n  Skillsmith · agent skills mined from behaviour  ->  http://127.0.0.1:{port}\n  API docs                                        ->  http://127.0.0.1:{port}/docs\n")
    uvicorn.run("skillsmith.server:create_app", factory=True, host="127.0.0.1", port=port, log_level="warning")
