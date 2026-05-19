"""Create database tables. Idempotent: run on every container start."""

from __future__ import annotations

from agentic_rag.db.models import Base
from agentic_rag.db.session import engine


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    print("[init_db] schema ready.")


if __name__ == "__main__":
    init_db()
