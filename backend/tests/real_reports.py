"""Saved reports of real runs for the tests that need papers, units, concepts and an outline together.

The real runs of the OARelatedWork dev targets (`data/oarw/sample`, not in git) were saved before DEC-ARCH-32, so their
outline has the older shape (one primary section per paper, optional secondary sections). The current model reads such an
outline as no outline, so these helpers reshape it: a section holds the papers whose primary or secondary section it
was; a paper of none is simply in no section (the saved runs did not require full coverage). The data stays the real one; only its shape changes. Once the dev targets are
run again with the current outline step, the reshaping becomes a no-op and can go."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

from app.models import ResearchReport


def current_outline(saved: Optional[dict]) -> Optional[dict]:
    if saved is None or "assignments" not in saved:
        return saved
    assignments = saved["assignments"]
    sections = []
    for section in saved["sections"]:
        ids = [
            a["paper_id"]
            for a in assignments
            if a["primary_section"] == section["name"] or section["name"] in a["secondary_sections"]
        ]
        if ids:
            sections.append({"name": section["name"], "definition": section["definition"], "paper_ids": ids})
    return {"sections": sections}


def load_reports(db_path: Path, limit: Optional[int] = None) -> list[ResearchReport]:
    """The saved reports of one database in report-id order, each with its outline in the current shape."""
    rows = sqlite3.connect(db_path).execute("select payload from reports").fetchall()
    reports = []
    for row in rows:
        data = json.loads(row[0])
        data["outline"] = current_outline(data.get("outline"))
        reports.append(ResearchReport.model_validate(data))
    reports.sort(key=lambda report: report.id)
    return reports[:limit] if limit else reports
