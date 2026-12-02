"""Small SQLite store shared by the API and the worker (one Docker volume)."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone

DB_PATH = os.environ.get("DB_PATH", "/data/invoices.db")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        with conn:  # commits on success, rolls back on error
            yield conn
    finally:
        conn.close()


def init():
    with connect() as c:
        c.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY, status TEXT NOT NULL, payload TEXT NOT NULL,
                result TEXT, reviewer TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS history (
                job_id TEXT PRIMARY KEY, vendor_id TEXT NOT NULL, invoice_number TEXT NOT NULL,
                date TEXT NOT NULL, total REAL NOT NULL, line_amounts TEXT NOT NULL);
        """)


def create_job(job_id, payload):
    with connect() as c:
        c.execute("INSERT INTO jobs VALUES (?, 'QUEUED', ?, NULL, NULL, ?, ?)",
                  (job_id, json.dumps(payload), _now(), _now()))


def set_status(job_id, status):
    with connect() as c:
        c.execute("UPDATE jobs SET status=?, updated_at=? WHERE job_id=?",
                  (status, _now(), job_id))


def finish_job(job_id, status, result):
    with connect() as c:
        c.execute("UPDATE jobs SET status=?, result=?, updated_at=? WHERE job_id=?",
                  (status, json.dumps(result, default=str), _now(), job_id))


def _job(row):
    job = dict(row)
    job["payload"] = json.loads(job["payload"])
    job["result"] = json.loads(job["result"]) if job["result"] else None
    return job


def get_job(job_id):
    with connect() as c:
        row = c.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
    return _job(row) if row else None


def list_jobs(status, limit=100):
    with connect() as c:
        rows = c.execute("SELECT * FROM jobs WHERE status=? ORDER BY created_at LIMIT ?",
                         (status, limit)).fetchall()
    return [_job(r) for r in rows]


def review(job_id, decision, reviewer):
    """Record a reviewer decision once, and only for jobs still waiting for review."""
    new_status = "APPROVED_BY_REVIEWER" if decision == "approve" else "REJECTED_BY_REVIEWER"
    with connect() as c:
        cursor = c.execute(
            "UPDATE jobs SET status=?, reviewer=?, updated_at=? "
            "WHERE job_id=? AND status='NEEDS_REVIEW'",
            (new_status, reviewer, _now(), job_id))
        return cursor.rowcount == 1


def add_history(job_id, record):
    with connect() as c:
        c.execute("INSERT OR REPLACE INTO history VALUES (?, ?, ?, ?, ?, ?)",
                  (job_id, record["vendor_id"], record["invoice_number"],
                   record["date"].isoformat(), record["total"],
                   json.dumps(record["line_amounts"])))


def history_for(vendor_id, exclude_job=None):
    with connect() as c:
        rows = c.execute("SELECT * FROM history WHERE vendor_id=? AND job_id<>?",
                         (vendor_id, exclude_job or "")).fetchall()
    return [{"vendor_id": r["vendor_id"], "invoice_number": r["invoice_number"],
             "date": date.fromisoformat(r["date"]), "total": r["total"],
             "line_amounts": json.loads(r["line_amounts"])} for r in rows]


def seed_history_if_empty(records):
    with connect() as c:
        if c.execute("SELECT COUNT(*) FROM history").fetchone()[0]:
            return
        c.executemany("INSERT INTO history VALUES (?, ?, ?, ?, ?, ?)",
                      [(f"seed-{i}", r["vendor_id"], r["invoice_number"], r["date"].isoformat(),
                        r["total"], json.dumps(r["line_amounts"])) for i, r in enumerate(records)])
