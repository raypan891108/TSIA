"""
共享 DB 連線池

用法：
    from api.db import db_conn

    with db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(...)
"""
import os
from contextlib import contextmanager

import psycopg2.pool
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

_pool: psycopg2.pool.ThreadedConnectionPool | None = None


def init_pool(minconn: int = 2, maxconn: int = 10) -> None:
    global _pool
    _pool = psycopg2.pool.ThreadedConnectionPool(
        minconn=minconn,
        maxconn=maxconn,
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


def close_pool() -> None:
    if _pool:
        _pool.closeall()


@contextmanager
def db_conn():
    """從連線池取出一條連線，用完自動歸還。"""
    assert _pool is not None, 'DB pool not initialized — call init_pool() first'
    conn = _pool.getconn()
    try:
        yield conn
    except Exception:
        conn.rollback()
        raise
    finally:
        _pool.putconn(conn)
