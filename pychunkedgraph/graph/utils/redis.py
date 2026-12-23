"""The redis connection, from the environment's settings, that the graph and ingest share."""

import os

import redis

REDIS_HOST = os.environ.get(
    "REDIS_SERVICE_HOST",
    os.environ.get("REDIS_HOST", "localhost"),
)
REDIS_PORT = os.environ.get(
    "REDIS_SERVICE_PORT",
    os.environ.get("REDIS_PORT", "6379"),
)
REDIS_PASSWORD = os.environ.get("REDIS_PASSWORD", "")
REDIS_URL = f"redis://:{REDIS_PASSWORD}@{REDIS_HOST}:{REDIS_PORT}/0"
CONNECTION = redis.Redis.from_url(REDIS_URL, socket_timeout=60)


def get_redis_connection(redis_url=REDIS_URL):
    if redis_url == REDIS_URL:
        return CONNECTION
    return redis.Redis.from_url(redis_url, socket_timeout=60)
