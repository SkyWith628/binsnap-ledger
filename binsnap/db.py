"""SQLite storage for BinSnap Ledger.

Tables:
- items: what the kitchen produces or stocks (croissant, soup, milk ...)
- prep_logs: how much of an item was prepared / put out on a given day
- waste_logs: how much of it was thrown away that day, and why
- snaps: one row per photo: the estimate, what the app decided (accept / weigh),
  and what was finally logged. Rows confirmed on a scale are the kitchen's calibration memory.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL DEFAULT 'other',
    unit TEXT NOT NULL DEFAULT 'portion',
    unit_cost REAL NOT NULL DEFAULT 0,
    kg_per_unit REAL NOT NULL DEFAULT 0.1
);
CREATE TABLE IF NOT EXISTS prep_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    day TEXT NOT NULL,
    qty REAL NOT NULL CHECK (qty >= 0),
    UNIQUE (item_id, day)
);
CREATE TABLE IF NOT EXISTS waste_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    day TEXT NOT NULL,
    qty REAL NOT NULL CHECK (qty >= 0),
    reason TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS snaps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    status TEXT NOT NULL DEFAULT 'pending',      -- pending | logged
    label TEXT NOT NULL DEFAULT '',
    thumb BLOB,
    z BLOB NOT NULL,                             -- 64 float32 photo coordinates
    log_pred REAL NOT NULL,                      -- global model, log grams
    difficulty REAL NOT NULL,
    novelty REAL NOT NULL,
    est_grams REAL NOT NULL,                     -- what the app showed (after kitchen correction)
    lo REAL NOT NULL,
    hi REAL NOT NULL,
    action TEXT NOT NULL,                        -- accept | weigh
    reason TEXT NOT NULL,
    reading_json TEXT NOT NULL DEFAULT '',       -- optional Claude reading
    final_grams REAL,
    source TEXT,                                 -- photo | scale
    waste_log_id INTEGER REFERENCES waste_logs(id) ON DELETE SET NULL,
    demo INTEGER NOT NULL DEFAULT 0              -- 1 = pre-loaded demo calibration reading
);
CREATE INDEX IF NOT EXISTS idx_waste_day ON waste_logs(day);
CREATE INDEX IF NOT EXISTS idx_prep_day ON prep_logs(day);
"""


def default_path() -> str:
    return os.environ.get("BINSNAP_DB", "binsnap.db")


def connect(path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or default_path(), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def clear(conn: sqlite3.Connection) -> None:
    with tx(conn):
        conn.execute("DELETE FROM snaps")
        conn.execute("DELETE FROM waste_logs")
        conn.execute("DELETE FROM prep_logs")
        conn.execute("DELETE FROM items")
        conn.execute("DELETE FROM sqlite_sequence")
