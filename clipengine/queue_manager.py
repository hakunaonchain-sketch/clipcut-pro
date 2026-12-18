"""SQLite-backed persistent multi-video job queue with bounded worker pool."""
from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_PREVIEW = "awaiting_preview"
    EXPORTING = "exporting"
    DONE = "done"
    FAILED = "failed"


@dataclass
class ClipJob:
    job_id: str
    chat_id: int
    source: str
    source_type: str
    status: str
    retries: int
    max_retries: int
    error: str
    workdir: str
    payload: Dict[str, Any]
    result: Dict[str, Any]
    created_at: float
    updated_at: float


class ClipJobQueue:
    """Persistent SQLite job queue + bounded worker pool."""

    def __init__(
        self,
        db_path: str | Path,
        work_root: Optional[str | Path] = None,
        max_workers: int = 1,
        max_retries: int = 2,
        max_pending_per_chat: int = 10,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.work_root = Path(work_root) if work_root else Path(tempfile.gettempdir()) / "clipcut_jobs"
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.max_workers = max(1, int(max_workers))
        self.max_retries = max(0, int(max_retries))
        self.max_pending_per_chat = max(1, int(max_pending_per_chat))
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._dispatcher_thread: Optional[threading.Thread] = None
        self._executor: Optional[ThreadPoolExecutor] = None
        self._in_flight: set[str] = set()
        self._init_db()
        self.recover_stale_jobs()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
        finally:
            conn.close()

    def checkpoint(self) -> None:
        """Flush SQLite WAL into main DB file for clean persistence."""
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    chat_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    retries INTEGER NOT NULL DEFAULT 0,
                    max_retries INTEGER NOT NULL DEFAULT 2,
                    error TEXT NOT NULL DEFAULT '',
                    workdir TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _row_to_job(self, row: sqlite3.Row) -> ClipJob:
        return ClipJob(
            job_id=row["job_id"],
            chat_id=row["chat_id"],
            source=row["source"],
            source_type=row["source_type"],
            status=row["status"],
            retries=row["retries"],
            max_retries=row["max_retries"],
            error=row["error"],
            workdir=row["workdir"],
            payload=json.loads(row["payload_json"] or "{}"),
            result=json.loads(row["result_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def recover_stale_jobs(self) -> int:
        now = time.time()
        recovered = 0
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status IN (?, ?)",
                (JobStatus.RUNNING.value, JobStatus.EXPORTING.value),
            ).fetchall()
            for r in rows:
                retries = int(r["retries"]) + 1
                if retries <= int(r["max_retries"]):
                    conn.execute(
                        "UPDATE jobs SET status = ?, retries = ?, error = ?, updated_at = ? WHERE job_id = ?",
                        (JobStatus.PENDING.value, retries, "Recovered after restart", now, r["job_id"]),
                    )
                else:
                    conn.execute(
                        "UPDATE jobs SET status = ?, retries = ?, error = ?, updated_at = ? WHERE job_id = ?",
                        (JobStatus.FAILED.value, retries, "Exceeded max retries after crash", now, r["job_id"]),
                    )
                recovered += 1
            conn.commit()
        return recovered

    def enqueue(
        self,
        chat_id: int,
        source: str,
        source_type: str = "youtube",
        payload: Optional[Dict[str, Any]] = None,
        max_retries: Optional[int] = None,
    ) -> ClipJob:
        with self._lock, self._connect() as conn:
            dup = conn.execute(
                "SELECT * FROM jobs WHERE chat_id = ? AND source = ? AND status IN (?, ?) ORDER BY created_at DESC LIMIT 1",
                (int(chat_id), source, JobStatus.PENDING.value, JobStatus.RUNNING.value),
            ).fetchone()
            if dup is not None:
                return self._row_to_job(dup)
            active_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM jobs WHERE chat_id = ? AND status IN (?, ?)",
                    (int(chat_id), JobStatus.PENDING.value, JobStatus.RUNNING.value),
                ).fetchone()[0]
            )
            if active_cnt >= self.max_pending_per_chat:
                raise RuntimeError(
                    f"Queue limit reached ({self.max_pending_per_chat} active jobs for this chat). Wait for current jobs to finish."
                )

        job_id = uuid.uuid4().hex[:8]
        workdir = str((self.work_root / f"job_{job_id}").resolve())
        Path(workdir).mkdir(parents=True, exist_ok=True)
        now = time.time()
        mr = self.max_retries if max_retries is None else max(0, int(max_retries))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, chat_id, source, source_type, status, retries, max_retries,
                                  error, workdir, payload_json, result_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 0, ?, '', ?, ?, '{}', ?, ?)
                """,
                (
                    job_id,
                    int(chat_id),
                    source,
                    source_type,
                    JobStatus.PENDING.value,
                    mr,
                    workdir,
                    json.dumps(payload or {}, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.commit()
        self._wake_event.set()
        job = self.get_job(job_id)
        assert job is not None
        return job

    def get_job(self, job_id: str) -> Optional[ClipJob]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, chat_id: Optional[int] = None, limit: int = 20) -> List[ClipJob]:
        with self._lock, self._connect() as conn:
            if chat_id is not None:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE chat_id = ? ORDER BY created_at DESC LIMIT ?",
                    (int(chat_id), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [self._row_to_job(r) for r in rows]

    def update_job(
        self,
        job_id: str,
        status: Optional[JobStatus | str] = None,
        error: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Optional[ClipJob]:
        fields = ["updated_at = ?"]
        vals: List[Any] = [time.time()]
        if status is not None:
            fields.append("status = ?")
            vals.append(status.value if isinstance(status, JobStatus) else str(status))
        if error is not None:
            fields.append("error = ?")
            vals.append(str(error)[:1000])
        if result is not None:
            fields.append("result_json = ?")
            vals.append(json.dumps(result, ensure_ascii=False))
        if payload is not None:
            fields.append("payload_json = ?")
            vals.append(json.dumps(payload, ensure_ascii=False))
        vals.append(job_id)

        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?", vals)
            conn.commit()
        return self.get_job(job_id)

    def cancel_pending(self, chat_id: int, job_id: Optional[str] = None) -> int:
        """Mark this chat's pending (not yet started) jobs as failed/cancelled. Returns how many were cancelled."""
        with self._lock, self._connect() as conn:
            sql = "SELECT job_id FROM jobs WHERE chat_id = ? AND status = ?"
            args: List[Any] = [int(chat_id), JobStatus.PENDING.value]
            if job_id:
                sql += " AND job_id = ?"
                args.append(job_id)
            ids = [r[0] for r in conn.execute(sql, args).fetchall()]
            for jid in ids:
                conn.execute(
                    "UPDATE jobs SET status = ?, error = ?, updated_at = ? WHERE job_id = ?",
                    (JobStatus.FAILED.value, "Cancelled by user", time.time(), jid),
                )
            conn.commit()
        return len(ids)

    def cleanup_job_workdir(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if not job:
            return False
        p = Path(job.workdir)
        if p.exists() and p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            return True
        return False

    def _claim_next_pending(self) -> Optional[ClipJob]:
        with self._lock, self._connect() as conn:
            if len(self._in_flight) >= self.max_workers:
                return None
            row = conn.execute(
                "SELECT * FROM jobs WHERE status = ? ORDER BY created_at ASC LIMIT 1",
                (JobStatus.PENDING.value,),
            ).fetchone()
            if not row:
                return None
            job_id = row["job_id"]
            conn.execute(
                "UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                (JobStatus.RUNNING.value, time.time(), job_id),
            )
            conn.commit()
            self._in_flight.add(job_id)
            return self.get_job(job_id)

    def start_workers(
        self,
        handler: Callable[[ClipJob], Optional[Dict[str, Any]]],
        on_error: Optional[Callable[[ClipJob, Exception], None]] = None,
        poll_interval_s: float = 0.2,
    ) -> None:
        if self._dispatcher_thread and self._dispatcher_thread.is_alive():
            return
        self._stop_event.clear()
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="clipworker")

        def run_one(job: ClipJob) -> None:
            try:
                res = handler(job)
                current = self.get_job(job.job_id)
                if current and current.status == JobStatus.RUNNING.value:
                    self.update_job(
                        job.job_id,
                        status=JobStatus.AWAITING_PREVIEW if res and res.get("awaiting_preview") else JobStatus.DONE,
                        result=res or current.result,
                        error="",
                    )
            except Exception as exc:
                current = self.get_job(job.job_id)
                retries = (current.retries if current else job.retries) + 1
                max_r = current.max_retries if current else job.max_retries
                if retries <= max_r:
                    with self._lock, self._connect() as conn:
                        conn.execute(
                            "UPDATE jobs SET status = ?, retries = ?, error = ?, updated_at = ? WHERE job_id = ?",
                            (JobStatus.PENDING.value, retries, str(exc)[:1000], time.time(), job.job_id),
                        )
                        conn.commit()
                else:
                    with self._lock, self._connect() as conn:
                        conn.execute(
                            "UPDATE jobs SET status = ?, retries = ?, error = ?, updated_at = ? WHERE job_id = ?",
                            (JobStatus.FAILED.value, retries, str(exc)[:1000], time.time(), job.job_id),
                        )
                        conn.commit()
                    if on_error:
                        try:
                            on_error(self.get_job(job.job_id) or job, exc)
                        except Exception:
                            pass
            finally:
                with self._lock:
                    self._in_flight.discard(job.job_id)
                self._wake_event.set()

        def dispatch_loop() -> None:
            while not self._stop_event.is_set():
                job = self._claim_next_pending()
                if job and self._executor:
                    self._executor.submit(run_one, job)
                    continue
                self._wake_event.wait(timeout=poll_interval_s)
                self._wake_event.clear()

        self._dispatcher_thread = threading.Thread(target=dispatch_loop, daemon=True, name="clipqueue-dispatch")
        self._dispatcher_thread.start()

    def stop_workers(self, wait: bool = True) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._dispatcher_thread:
            self._dispatcher_thread.join(timeout=5.0)
        if self._executor:
            self._executor.shutdown(wait=wait)
            self._executor = None

    def wait_until_idle(self, timeout_s: float = 30.0) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            with self._lock, self._connect() as conn:
                cnt = conn.execute(
                    "SELECT COUNT(*) FROM jobs WHERE status IN (?, ?)",
                    (JobStatus.PENDING.value, JobStatus.RUNNING.value),
                ).fetchone()[0]
                if cnt == 0 and not self._in_flight:
                    return True
            time.sleep(0.05)
        return False
