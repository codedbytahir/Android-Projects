from __future__ import annotations

import os
from rq import Queue, Worker, Connection
import redis


def start_worker():
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    conn = redis.from_url(redis_url)
    with Connection(conn):
        worker = Worker([Queue("video")])
        worker.work()


if __name__ == "__main__":
    start_worker()