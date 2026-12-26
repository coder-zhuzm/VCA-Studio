"""Read the two persisted V3 auto-refine attempt history formats."""
from __future__ import annotations

from typing import Any


def group_attempt_history(history: Any) -> dict[str, list[dict[str, Any]]]:
    """Keep all valid rows (including budget metadata), in per-phrase order."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    groups = history.items() if isinstance(history, dict) else [(None, history)]
    for group_id, rows in groups:
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            pid = group_id if group_id is not None else row.get("phrase_id")
            if isinstance(pid, str) and pid:
                grouped.setdefault(pid, []).append(row)
    return grouped
