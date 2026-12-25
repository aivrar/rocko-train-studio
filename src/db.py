"""SQLite record store with optimistic revisions."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager

from . import paths
from .paths import ToolError

CONFLICT = "apps.revision_conflict"


@contextmanager
def _connect():
    paths.data_dir().mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(paths.data_dir() / "studio.db", timeout=30, isolation_level=None)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS records(kind TEXT, id TEXT, revision INTEGER, "
            "updated REAL, data TEXT, PRIMARY KEY(kind, id))"
        )
        yield conn
    finally:
        conn.close()


def _row(row) -> dict:
    record = json.loads(row[2])
    record["revision"] = row[1]
    return record


def get(kind: str, key: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT id, revision, data FROM records WHERE kind=? AND id=?", (kind, key)).fetchone()
    return _row(row) if row else None


def require(kind: str, key: str) -> dict:
    record = get(kind, key)
    if record is None:
        raise ToolError(f"{kind}.not_found", f"Unknown {kind} id: {key}")
    return record


def list_all(kind: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, revision, data FROM records WHERE kind=? ORDER BY updated DESC", (kind,)
        ).fetchall()
    return [_row(r) for r in rows]


def check_revision(record: dict, expected: object) -> None:
    if expected is None or expected != record["revision"]:
        raise ToolError(
            CONFLICT,
            f"Revision conflict: current revision is {record['revision']}, expected_revision was {expected}.",
            record["revision"],
        )


def save(kind: str, key: str, data: dict, expected: int | None = None) -> dict:
    """Insert, or update only when expected matches the stored revision."""
    data = {k: v for k, v in data.items() if k != "revision"}
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT revision FROM records WHERE kind=? AND id=?", (kind, key)).fetchone()
        if row is None:
            if expected not in (None, 0):
                conn.execute("ROLLBACK")
                raise ToolError(CONFLICT, "Record no longer exists.", 0)
            revision = 1
        else:
            if expected != row[0]:
                conn.execute("ROLLBACK")
                check_revision({"revision": row[0]}, expected)
            revision = row[0] + 1
        conn.execute(
            "INSERT OR REPLACE INTO records VALUES(?,?,?,?,?)",
            (kind, key, revision, time.time(), json.dumps(data)),
        )
        conn.execute("COMMIT")
    data["revision"] = revision
    return data


def transition(kind: str, key: str, allowed_from: tuple, changes: dict) -> dict | None:
    """Atomically apply changes if the record's status is in allowed_from."""
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT id, revision, data FROM records WHERE kind=? AND id=?", (kind, key)).fetchone()
        if row is None or json.loads(row[2]).get("status") not in allowed_from:
            conn.execute("ROLLBACK")
            return None
        data = json.loads(row[2])
        data.update(changes)
        revision = row[1] + 1
        conn.execute(
            "UPDATE records SET revision=?, updated=?, data=? WHERE kind=? AND id=?",
            (revision, time.time(), json.dumps(data), kind, key),
        )
        conn.execute("COMMIT")
    data["revision"] = revision
    return data


def delete(kind: str, key: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM records WHERE kind=? AND id=?", (kind, key))
