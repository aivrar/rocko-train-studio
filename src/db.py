"""SQLite record store with WAL mode, busy_timeout=30000, optimistic revisions and host co-driving sync."""
from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import time

from . import paths
from .paths import ToolError

CONFLICT = "apps.revision_conflict"
BUSY_TIMEOUT_MS = 30000
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS records(kind TEXT, id TEXT, revision INTEGER, "
    "updated REAL, data TEXT, PRIMARY KEY(kind, id))"
)


def _studio_db_file():
    return paths.data_dir() / "studio.db"


def _touch_host_app_state() -> None:
    """Increment host app.sqlite3 app_state.state_revision when running under RockoAppsHost."""
    host_db = paths.host_db_path()
    if host_db is None or not host_db.is_file() or host_db.is_symlink():
        return
    try:
        conn = sqlite3.connect(str(host_db), timeout=30.0)
        try:
            conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA journal_mode = WAL")
            has_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='app_state'"
            ).fetchone()
            if not has_table:
                return
            cols = {r[1] for r in conn.execute("PRAGMA table_info(app_state)").fetchall()}
            now_ns = time.time_ns()
            if "state_revision" in cols and "updated_at_ns" in cols:
                conn.execute(
                    "UPDATE app_state SET state_revision = state_revision + 1, updated_at_ns = ? WHERE id = 1",
                    (now_ns,),
                )
                conn.commit()
            elif "state_revision" in cols:
                conn.execute("UPDATE app_state SET state_revision = state_revision + 1 WHERE id = 1")
                conn.commit()
        finally:
            conn.close()
    except sqlite3.Error:
        pass


@contextmanager
def _connect(read_only: bool = False):
    db_file = _studio_db_file()
    if read_only:
        if not db_file.is_file():
            conn = sqlite3.connect(":memory:")
            try:
                conn.execute(_SCHEMA)
                yield conn
            finally:
                conn.close()
            return
        uri = db_file.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=30.0, isolation_level=None)
        try:
            conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
            yield conn
        finally:
            conn.close()
        return

    paths.require_writable()
    paths.data_dir().mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_file, timeout=30.0, isolation_level=None)
    try:
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute(_SCHEMA)
        yield conn
    finally:
        conn.close()


def _row(row) -> dict:
    record = json.loads(row[2])
    record["revision"] = row[1]
    return record


def get(kind: str, key: str) -> dict | None:
    with _connect(read_only=paths.is_read_only()) as conn:
        try:
            row = conn.execute("SELECT id, revision, data FROM records WHERE kind=? AND id=?", (kind, key)).fetchone()
        except sqlite3.OperationalError:
            return None
    return _row(row) if row else None


def require(kind: str, key: str) -> dict:
    record = get(kind, key)
    if record is None:
        raise ToolError(f"{kind}.not_found", f"Unknown {kind} id: {key}")
    return record


def list_all(kind: str) -> list[dict]:
    with _connect(read_only=paths.is_read_only()) as conn:
        try:
            rows = conn.execute(
                "SELECT id, revision, data FROM records WHERE kind=? ORDER BY updated DESC", (kind,)
            ).fetchall()
        except sqlite3.OperationalError:
            return []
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
    paths.require_writable()
    data = {k: v for k, v in data.items() if k != "revision"}
    with _connect(read_only=False) as conn:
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
    _touch_host_app_state()
    data["revision"] = revision
    return data


def transition(kind: str, key: str, allowed_from: tuple, changes: dict) -> dict | None:
    """Atomically apply changes if the record's status is in allowed_from."""
    paths.require_writable()
    with _connect(read_only=False) as conn:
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
    _touch_host_app_state()
    data["revision"] = revision
    return data


def delete(kind: str, key: str) -> None:
    paths.require_writable()
    with _connect(read_only=False) as conn:
        conn.execute("DELETE FROM records WHERE kind=? AND id=?", (kind, key))
    _touch_host_app_state()
