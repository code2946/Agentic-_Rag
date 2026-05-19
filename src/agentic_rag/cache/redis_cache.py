"""Thin Redis JSON cache."""

from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache

import redis

from agentic_rag.config import get_settings

log = logging.getLogger("cache")


class RedisCache:
    def __init__(self) -> None:
        s = get_settings()
        self.ttl = s.redis_ttl_seconds
        self.client = redis.Redis(
            host=s.redis_host, port=s.redis_port, decode_responses=True, socket_timeout=2.0
        )

    @staticmethod
    def key(namespace: str, value: str) -> str:
        digest = hashlib.sha1(value.strip().lower().encode("utf-8")).hexdigest()
        return f"{namespace}:{digest}"

    def get(self, key: str) -> dict | None:
        try:
            raw = self.client.get(key)
        except redis.RedisError as exc:
            log.warning("redis get failed: %s", exc)
            return None
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def set(self, key: str, value: dict) -> None:
        try:
            self.client.set(key, json.dumps(value), ex=self.ttl)
        except redis.RedisError as exc:
            log.warning("redis set failed: %s", exc)


@lru_cache
def get_cache() -> RedisCache:
    return RedisCache()
