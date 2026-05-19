"""Block until Postgres, OpenSearch, and Redis are reachable."""

from __future__ import annotations

import socket
import sys
import time

import httpx

from agentic_rag.config import get_settings

TIMEOUT = 120


def wait_tcp(host: str, port: int, timeout: int = TIMEOUT) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2):
                print(f"[wait] {host}:{port} reachable")
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"{host}:{port} not reachable after {timeout}s")


def wait_opensearch(url: str, timeout: int = TIMEOUT) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/_cluster/health", timeout=3.0)
            if r.status_code == 200 and r.json().get("status") in {"green", "yellow"}:
                print(f"[wait] opensearch healthy at {url}")
                return
        except httpx.HTTPError:
            pass
        time.sleep(2)
    raise RuntimeError(f"opensearch not healthy at {url}")


def main() -> None:
    s = get_settings()
    wait_tcp(s.postgres_host, s.postgres_port)
    wait_tcp(s.redis_host, s.redis_port)
    wait_opensearch(s.opensearch_url)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[wait] FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
