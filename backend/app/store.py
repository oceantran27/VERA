"""Persistence of finished reports: `ReportStore` is the interface, `SQLiteReportStore` keeps one JSON payload per report in
the table `reports` (a `threading.Lock` guards every access), `InMemoryReportStore` is an in-memory implementation of the same interface.
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Optional, Protocol

from app.models import ReportSummary, ResearchReport


class ReportStore(Protocol):
    def save(self, report: ResearchReport) -> None: ...

    def get(self, report_id: str) -> Optional[ResearchReport]: ...

    def list_reports(self, limit: int = 20) -> list[ReportSummary]: ...

    def clear(self) -> None: ...


class InMemoryReportStore:
    def __init__(self) -> None:
        self._reports: dict[str, ResearchReport] = {}
        self._lock = Lock()

    def save(self, report: ResearchReport) -> None:
        with self._lock:
            self._reports[report.id] = report

    def get(self, report_id: str) -> Optional[ResearchReport]:
        with self._lock:
            return self._reports.get(report_id)

    def list_reports(self, limit: int = 20) -> list[ReportSummary]:
        """Summaries of the stored reports, newest first."""
        with self._lock:
            reports = sorted(self._reports.values(), key=lambda item: item.created_at, reverse=True)
        return [
            ReportSummary(
                id=report.id,
                question=report.question,
                created_at=report.created_at,
                paper_count=len(report.papers),
                warning_count=len(report.warnings),
            )
            for report in reports[:limit]
        ]

    def clear(self) -> None:
        with self._lock:
            self._reports.clear()


class SQLiteReportStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def save(self, report: ResearchReport) -> None:
        payload = report.model_dump_json()
        with self._lock:
            with self._connect() as connection:
                connection.execute(
                    "INSERT OR REPLACE INTO reports (id, payload) VALUES (?, ?)",
                    (report.id, payload),
                )
                connection.commit()

    def get(self, report_id: str) -> Optional[ResearchReport]:
        with self._lock:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT payload FROM reports WHERE id = ?",
                    (report_id,),
                ).fetchone()
        if not row:
            return None
        return ResearchReport.model_validate_json(row[0])

    def list_reports(self, limit: int = 20) -> list[ReportSummary]:
        """Summaries of the saved reports, newest first."""
        with self._lock:
            with self._connect() as connection:
                rows = connection.execute("SELECT payload FROM reports").fetchall()
        summaries: list[ReportSummary] = []
        for row in rows:
            try:
                report = ResearchReport.model_validate_json(row[0])
                summaries.append(
                    ReportSummary(
                        id=report.id,
                        question=report.question,
                        created_at=report.created_at,
                        paper_count=len(report.papers),
                        warning_count=len(report.warnings),
                    )
                )
            except Exception:
                try:
                    data = json.loads(row[0])
                    created_at_val = data.get("created_at")
                    if isinstance(created_at_val, str):
                        created_at_dt = datetime.fromisoformat(
                            created_at_val.replace("Z", "+00:00")
                        )
                    else:
                        created_at_dt = datetime.now(timezone.utc)
                    summaries.append(
                        ReportSummary(
                            id=data.get("id", ""),
                            question=data.get("question", ""),
                            created_at=created_at_dt,
                            paper_count=len(data.get("papers", [])),
                            warning_count=len(data.get("warnings", [])),
                        )
                    )
                except Exception:
                    continue
        summaries.sort(key=lambda item: item.created_at, reverse=True)
        return summaries[:limit]

    def clear(self) -> None:
        with self._lock:
            with self._connect() as connection:
                connection.execute("DELETE FROM reports")
                connection.commit()
