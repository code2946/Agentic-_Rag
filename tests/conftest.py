"""Shared fixtures. We avoid spinning real services for unit tests."""

import os
import sys
from pathlib import Path

# Ensure src/ is importable when running pytest from repo root.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("OPENSEARCH_HOST", "localhost")
os.environ.setdefault("REDIS_HOST", "localhost")
