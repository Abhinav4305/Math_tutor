import os
import sys
from pathlib import Path

# Make `app` and `tests` importable and keep tests offline.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SEEKHO_LLM_BACKEND", "fake")
os.environ.setdefault("SEEKHO_RATE_LIMIT", "1000")
