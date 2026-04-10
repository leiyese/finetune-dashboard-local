from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path


DB_LOCK = threading.RLock()
METRIC_KEYS = (
    "loss",
    "grad_norm",
    "ram_percent",
    "unified_memory_percent",
    "gpu_util_percent",
)


@contextmanager
def _connect(db_path: Path):
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON;")
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with DB_LOCK, _connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                status TEXT NOT NULL,
                final_loss REAL,
                duration_seconds REAL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS run_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                metric_type TEXT NOT NULL,
                value REAL NOT NULL,
                step INTEGER,
                timestamp TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS run_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                level TEXT NOT NULL,
                message TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_run_metrics_run_id ON run_metrics(run_id);
            CREATE INDEX IF NOT EXISTS idx_run_logs_run_id ON run_logs(run_id);
            """
        )


def create_run(
    db_path: Path,
    *,
    model_name: str,
    dataset_name: str,
    start_time: str,
    created_at: str,
    status: str = "running",
) -> int:
    with DB_LOCK, _connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO runs(model_name, dataset_name, status, start_time, created_at)
            VALUES (?, ?, ?, ?, ?);
            """,
            (model_name, dataset_name, status, start_time, created_at),
        )
        return int(cursor.lastrowid)


def update_run_completion(
    db_path: Path,
    *,
    run_id: int,
    status: str,
    end_time: str,
    duration_seconds: float,
    final_loss: float | None,
) -> None:
    with DB_LOCK, _connect(db_path) as connection:
        connection.execute(
            """
            UPDATE runs
            SET status = ?, end_time = ?, duration_seconds = ?, final_loss = ?
            WHERE id = ?;
            """,
            (status, end_time, duration_seconds, final_loss, run_id),
        )


def insert_metric(
    db_path: Path,
    *,
    run_id: int,
    metric_type: str,
    value: float,
    timestamp: str,
    step: int | None = None,
) -> None:
    with DB_LOCK, _connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO run_metrics(run_id, metric_type, value, step, timestamp)
            VALUES (?, ?, ?, ?, ?);
            """,
            (run_id, metric_type, value, step, timestamp),
        )


def insert_log(
    db_path: Path,
    *,
    run_id: int,
    level: str,
    message: str,
    timestamp: str,
) -> None:
    with DB_LOCK, _connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO run_logs(run_id, level, message, timestamp)
            VALUES (?, ?, ?, ?);
            """,
            (run_id, level, message, timestamp),
        )


def list_runs(db_path: Path, *, limit: int = 200) -> list[dict]:
    with DB_LOCK, _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                model_name,
                dataset_name,
                status,
                final_loss,
                duration_seconds,
                start_time,
                end_time,
                created_at
            FROM runs
            ORDER BY id DESC
            LIMIT ?;
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_run_detail(db_path: Path, run_id: int) -> dict | None:
    with DB_LOCK, _connect(db_path) as connection:
        run_row = connection.execute(
            """
            SELECT
                id,
                model_name,
                dataset_name,
                status,
                final_loss,
                duration_seconds,
                start_time,
                end_time
            FROM runs
            WHERE id = ?;
            """,
            (run_id,),
        ).fetchone()
        if run_row is None:
            return None

        metric_rows = connection.execute(
            """
            SELECT metric_type, value, step, timestamp
            FROM run_metrics
            WHERE run_id = ?
            ORDER BY id ASC;
            """,
            (run_id,),
        ).fetchall()
        log_rows = connection.execute(
            """
            SELECT level, message, timestamp
            FROM run_logs
            WHERE run_id = ?
            ORDER BY id ASC;
            """,
            (run_id,),
        ).fetchall()

    metrics: dict[str, list[dict]] = {metric_key: [] for metric_key in METRIC_KEYS}
    for row in metric_rows:
        metric_type = row["metric_type"]
        point = {
            "timestamp": row["timestamp"],
            "value": float(row["value"]),
            "step": row["step"],
        }
        if metric_type not in metrics:
            metrics[metric_type] = []
        metrics[metric_type].append(point)

    logs = [
        {
            "timestamp": row["timestamp"],
            "level": row["level"],
            "message": row["message"],
        }
        for row in log_rows
    ]

    detail = dict(run_row)
    detail["metrics"] = metrics
    detail["logs"] = logs
    return detail
