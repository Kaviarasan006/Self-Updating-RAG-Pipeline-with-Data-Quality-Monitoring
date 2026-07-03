"""
monitoring/metrics_store.py

Lightweight SQLite-backed metrics log so the Streamlit dashboard (and any
alerting you bolt on later) has a queryable history of pipeline runs,
drift scores, and retrieval eval results — instead of metrics living only
in log files.
"""
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT NOT NULL,
    new_docs INTEGER,
    changed_docs INTEGER,
    deleted_docs INTEGER,
    quarantined_docs INTEGER,
    chunks_upserted INTEGER
);

CREATE TABLE IF NOT EXISTS drift_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT NOT NULL,
    cosine_distance_from_baseline REAL,
    batch_size INTEGER,
    alert_triggered INTEGER
);

CREATE TABLE IF NOT EXISTS retrieval_evals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT NOT NULL,
    precision_at_k REAL,
    recall_at_k REAL,
    faithfulness_score REAL,
    num_questions INTEGER,
    alert_triggered INTEGER
);
"""


@contextmanager
def get_conn():
    conn = sqlite3.connect(settings.METRICS_DB_PATH)
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def log_pipeline_run(new_docs, changed_docs, deleted_docs, quarantined_docs, chunks_upserted):
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO pipeline_runs
               (run_at, new_docs, changed_docs, deleted_docs, quarantined_docs, chunks_upserted)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (datetime.now(timezone.utc).isoformat(), new_docs, changed_docs,
             deleted_docs, quarantined_docs, chunks_upserted),
        )


def log_drift_score(cosine_distance, batch_size, alert_triggered):
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO drift_scores
               (run_at, cosine_distance_from_baseline, batch_size, alert_triggered)
               VALUES (?, ?, ?, ?)""",
            (datetime.now(timezone.utc).isoformat(), cosine_distance, batch_size, int(alert_triggered)),
        )


def log_retrieval_eval(precision_at_k, recall_at_k, faithfulness_score, num_questions, alert_triggered):
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO retrieval_evals
               (run_at, precision_at_k, recall_at_k, faithfulness_score, num_questions, alert_triggered)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (datetime.now(timezone.utc).isoformat(), precision_at_k, recall_at_k,
             faithfulness_score, num_questions, int(alert_triggered)),
        )


def fetch_recent(table: str, limit: int = 50):
    assert table in {"pipeline_runs", "drift_scores", "retrieval_evals"}
    with get_conn() as conn:
        cur = conn.execute(f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?", (limit,))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]
