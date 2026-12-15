"""SQLite persistence for per-run conversation state and per-turn idempotency.

`runs` holds the full LLM message list (including tool calls/results, which
the evaluator's visible history does not contain) plus small run facts.
`turns` caches the exact response for each (run_id, turn_id) so transport
retries replay the answer instead of re-running the agent.
"""

import json
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    messages TEXT NOT NULL,
    facts TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    run_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    response TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (run_id, turn_id)
);
"""


@dataclass
class RunState:
    run_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    # Non-secret facts the code enforces on: registered patient, booked appointments.
    facts: dict[str, Any] = field(default_factory=dict)


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


def load_run(conn: sqlite3.Connection, run_id: str) -> RunState | None:
    row = conn.execute("SELECT messages, facts FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    return RunState(run_id=run_id, messages=json.loads(row[0]), facts=json.loads(row[1]))


def load_turn_response(conn: sqlite3.Connection, run_id: str, turn_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT response FROM turns WHERE run_id = ? AND turn_id = ?", (run_id, turn_id)
    ).fetchone()
    return json.loads(row[0]) if row else None


def save_run(conn: sqlite3.Connection, run: RunState) -> None:
    """Checkpoint run state mid-turn, so API side effects (patient, booking) survive a failed turn."""
    with conn:
        conn.execute("BEGIN")
        _upsert_run(conn, run, time.time())


def save_turn(conn: sqlite3.Connection, run: RunState, turn_id: str, response: dict[str, Any]) -> None:
    """Persist run state and the turn's response in one transaction."""
    now = time.time()
    with conn:
        conn.execute("BEGIN")
        _upsert_run(conn, run, now)
        conn.execute(
            "INSERT OR REPLACE INTO turns (run_id, turn_id, response, created_at) VALUES (?, ?, ?, ?)",
            (run.run_id, turn_id, json.dumps(response), now),
        )


def _upsert_run(conn: sqlite3.Connection, run: RunState, now: float) -> None:
    conn.execute(
        "INSERT INTO runs (run_id, messages, facts, updated_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(run_id) DO UPDATE SET messages = excluded.messages, "
        "facts = excluded.facts, updated_at = excluded.updated_at",
        (run.run_id, json.dumps(run.messages), json.dumps(run.facts), now),
    )
