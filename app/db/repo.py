"""Thread-safe SQLite WAL repository for VCA-Studio V2 control plane."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _jdump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _jload(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


class SQLiteRepo:
    """SQLite WAL-mode repository managing compute_nodes, datasets, models, projects, jobs, settings."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._lock, self._connect() as conn:
            conn.executescript(schema_sql)
            # Ensure a default local compute node always exists
            row = conn.execute("SELECT id FROM compute_nodes WHERE id = 'node_local'").fetchone()
            if row is None:
                now = utc_now()
                any_active = conn.execute(
                    "SELECT id FROM compute_nodes WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                conn.execute(
                    """
                    INSERT INTO compute_nodes (id, name, node_type, config_json, status, is_active, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "node_local",
                        "本机算力 (Local)",
                        "local",
                        _jdump({"python_executable": "", "device": "auto"}),
                        "ready",
                        0 if any_active else 1,
                        now,
                        now,
                    ),
                )

    def get_journal_mode(self) -> str:
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    # ------------------------------------------------------------------
    # Compute Nodes
    # ------------------------------------------------------------------
    def _row_to_node(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "node_type": row["node_type"],
            "config": _jload(row["config_json"], {}),
            "status": row["status"],
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_compute_nodes(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM compute_nodes ORDER BY is_active DESC, created_at ASC"
            ).fetchall()
            return [self._row_to_node(r) for r in rows]

    def get_compute_node(self, node_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM compute_nodes WHERE id = ?", (node_id,)).fetchone()
            return self._row_to_node(row) if row else None

    def get_active_compute_node(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM compute_nodes WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if row:
                return self._row_to_node(row)
            fallback = conn.execute("SELECT * FROM compute_nodes LIMIT 1").fetchone()
            assert fallback is not None
            return self._row_to_node(fallback)

    def upsert_compute_node(
        self,
        *,
        name: str,
        node_type: str,
        config: dict[str, Any],
        node_id: str | None = None,
        status: str = "idle",
        is_active: bool = False,
    ) -> dict[str, Any]:
        if node_type not in ("local", "autodl_ssh", "colab_drive"):
            raise ValueError(f"Unsupported node_type: {node_type}")
        nid = node_id or new_id("node")
        now = utc_now()
        with self._lock, self._connect() as conn:
            if is_active:
                conn.execute("UPDATE compute_nodes SET is_active = 0")
            existing = conn.execute("SELECT id FROM compute_nodes WHERE id = ?", (nid,)).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE compute_nodes
                    SET name = ?, node_type = ?, config_json = ?, status = ?, is_active = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (name, node_type, _jdump(config), status, 1 if is_active else 0, now, nid),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO compute_nodes (id, name, node_type, config_json, status, is_active, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (nid, name, node_type, _jdump(config), status, 1 if is_active else 0, now, now),
                )
            row = conn.execute("SELECT * FROM compute_nodes WHERE id = ?", (nid,)).fetchone()
            assert row is not None
            return self._row_to_node(row)

    def set_active_compute_node(self, node_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM compute_nodes WHERE id = ?", (node_id,)).fetchone()
            if row is None:
                raise KeyError(f"Compute node not found: {node_id}")
            conn.execute("UPDATE compute_nodes SET is_active = 0")
            conn.execute(
                "UPDATE compute_nodes SET is_active = 1, updated_at = ? WHERE id = ?",
                (utc_now(), node_id),
            )
            updated = conn.execute("SELECT * FROM compute_nodes WHERE id = ?", (node_id,)).fetchone()
            assert updated is not None
            return self._row_to_node(updated)

    def delete_compute_node(self, node_id: str) -> bool:
        if node_id == "node_local":
            raise ValueError("Cannot delete built-in local compute node")
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM compute_nodes WHERE id = ?", (node_id,))
            if cur.rowcount > 0:
                active = conn.execute(
                    "SELECT id FROM compute_nodes WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                if active is None:
                    conn.execute("UPDATE compute_nodes SET is_active = 1 WHERE id = 'node_local'")
                return True
            return False

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------
    def _row_to_dataset(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "status": row["status"],
            "files": _jload(row["files_json"], []),
            "qc_report": _jload(row["qc_report_json"], {}),
            "output_dir": row["output_dir"],
            "total_song_sec": float(row["total_song_sec"]),
            "total_speech_sec": float(row["total_speech_sec"]),
            "speech_ratio": float(row["speech_ratio"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_dataset(self, name: str, files: list[dict[str, Any]] | None = None, output_dir: str = "") -> dict[str, Any]:
        did = new_id("ds")
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (id, name, status, files_json, output_dir, created_at, updated_at)
                VALUES (?, ?, 'draft', ?, ?, ?, ?)
                """,
                (did, name.strip() or did, _jdump(files or []), output_dir, now, now),
            )
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (did,)).fetchone()
            assert row is not None
            return self._row_to_dataset(row)

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
            return [self._row_to_dataset(r) for r in rows]

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            return self._row_to_dataset(row) if row else None

    def update_dataset(self, dataset_id: str, **fields: Any) -> dict[str, Any]:
        mapping = {
            "name": "name",
            "status": "status",
            "files": ("files_json", _jdump),
            "qc_report": ("qc_report_json", _jdump),
            "output_dir": "output_dir",
            "total_song_sec": "total_song_sec",
            "total_speech_sec": "total_speech_sec",
            "speech_ratio": "speech_ratio",
        }
        sets: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            if k not in mapping:
                continue
            col = mapping[k]
            if isinstance(col, tuple):
                sets.append(f"{col[0]} = ?")
                vals.append(col[1](v))
            else:
                sets.append(f"{col} = ?")
                vals.append(v)
        sets.append("updated_at = ?")
        vals.append(utc_now())
        vals.append(dataset_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE datasets SET {', '.join(sets)} WHERE id = ?", vals)
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if row is None:
                raise KeyError(f"Dataset not found: {dataset_id}")
            return self._row_to_dataset(row)

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    def _row_to_model(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "framework": row["framework"],
            "sample_rate": int(row["sample_rate"]),
            "checkpoint_path": row["checkpoint_path"],
            "index_path": row["index_path"],
            "profile": _jload(row["profile_json"], {}),
            "dataset_id": row["dataset_id"],
            "status": row["status"],
            "is_default": bool(row["is_default"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_model(
        self,
        *,
        name: str,
        checkpoint_path: str = "",
        index_path: str = "",
        framework: str = "rvc_v2",
        sample_rate: int = 48000,
        profile: dict[str, Any] | None = None,
        dataset_id: str | None = None,
        status: str = "ready",
        model_id: str | None = None,
    ) -> dict[str, Any]:
        mid = model_id or new_id("mdl")
        now = utc_now()
        with self._lock, self._connect() as conn:
            has_default = conn.execute("SELECT id FROM models WHERE is_default = 1 LIMIT 1").fetchone()
            conn.execute(
                """
                INSERT INTO models (
                    id, name, framework, sample_rate, checkpoint_path, index_path,
                    profile_json, dataset_id, status, is_default, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    name.strip() or mid,
                    framework,
                    int(sample_rate),
                    checkpoint_path,
                    index_path,
                    _jdump(profile or {}),
                    dataset_id,
                    status,
                    0 if has_default else 1,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM models WHERE id = ?", (mid,)).fetchone()
            assert row is not None
            return self._row_to_model(row)

    def list_models(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM models ORDER BY is_default DESC, created_at DESC"
            ).fetchall()
            return [self._row_to_model(r) for r in rows]

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
            return self._row_to_model(row) if row else None

    def update_model(self, model_id: str, **fields: Any) -> dict[str, Any]:
        mapping = {
            "name": "name",
            "checkpoint_path": "checkpoint_path",
            "index_path": "index_path",
            "sample_rate": "sample_rate",
            "profile": ("profile_json", _jdump),
            "status": "status",
            "dataset_id": "dataset_id",
        }
        sets: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            if k not in mapping:
                continue
            col = mapping[k]
            if isinstance(col, tuple):
                sets.append(f"{col[0]} = ?")
                vals.append(col[1](v))
            else:
                sets.append(f"{col} = ?")
                vals.append(v)
        sets.append("updated_at = ?")
        vals.append(utc_now())
        vals.append(model_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE models SET {', '.join(sets)} WHERE id = ?", vals)
            row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
            if row is None:
                raise KeyError(f"Model not found: {model_id}")
            return self._row_to_model(row)

    def set_default_model(self, model_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT id FROM models WHERE id = ?", (model_id,)).fetchone()
            if row is None:
                raise KeyError(f"Model not found: {model_id}")
            conn.execute("UPDATE models SET is_default = 0")
            conn.execute(
                "UPDATE models SET is_default = 1, updated_at = ? WHERE id = ?",
                (utc_now(), model_id),
            )
            updated = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
            assert updated is not None
            return self._row_to_model(updated)

    def delete_model(self, model_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------
    def _row_to_project(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "source_audio_path": row["source_audio_path"],
            "model_id": row["model_id"],
            "status": row["status"],
            "stems": _jload(row["stems_json"], {}),
            "score": _jload(row["score_json"], {}),
            "mix_params": _jload(row["mix_params_json"], {}),
            "output_path": row["output_path"],
            "project_dir": row["project_dir"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_project(
        self,
        *,
        name: str,
        source_audio_path: str = "",
        model_id: str | None = None,
        project_dir: str = "",
        project_id: str | None = None,
    ) -> dict[str, Any]:
        pid = project_id or new_id("prj")
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (
                    id, name, source_audio_path, model_id, status, project_dir, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, 'created', ?, ?, ?)
                """,
                (pid, name.strip() or pid, source_audio_path, model_id, project_dir, now, now),
            )
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
            assert row is not None
            return self._row_to_project(row)

    def list_projects(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
            return [self._row_to_project(r) for r in rows]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            return self._row_to_project(row) if row else None

    def update_project(self, project_id: str, **fields: Any) -> dict[str, Any]:
        mapping = {
            "name": "name",
            "source_audio_path": "source_audio_path",
            "model_id": "model_id",
            "status": "status",
            "stems": ("stems_json", _jdump),
            "score": ("score_json", _jdump),
            "mix_params": ("mix_params_json", _jdump),
            "output_path": "output_path",
            "project_dir": "project_dir",
        }
        sets: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            if k not in mapping:
                continue
            col = mapping[k]
            if isinstance(col, tuple):
                sets.append(f"{col[0]} = ?")
                vals.append(col[1](v))
            else:
                sets.append(f"{col} = ?")
                vals.append(v)
        sets.append("updated_at = ?")
        vals.append(utc_now())
        vals.append(project_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE projects SET {', '.join(sets)} WHERE id = ?", vals)
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if row is None:
                raise KeyError(f"Project not found: {project_id}")
            return self._row_to_project(row)

    def delete_project(self, project_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------
    def _row_to_job(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "dataset_id": row["dataset_id"],
            "model_id": row["model_id"],
            "job_type": row["job_type"],
            "node_id": row["node_id"],
            "status": row["status"],
            "stage": row["stage"],
            "progress": float(row["progress"]),
            "payload": _jload(row["payload_json"], {}),
            "result": _jload(row["result_json"], {}),
            "error": row["error"],
            "logs": _jload(row["logs_json"], []),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_job(
        self,
        *,
        job_type: str,
        payload: dict[str, Any],
        node_id: str | None = None,
        project_id: str | None = None,
        dataset_id: str | None = None,
        model_id: str | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        jid = job_id or new_id("job")
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, project_id, dataset_id, model_id, job_type, node_id,
                    status, stage, progress, payload_json, result_json, error, logs_json,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'pending', 'queued', 0.0, ?, '{}', '', '[]', ?, ?)
                """,
                (jid, project_id, dataset_id, model_id, job_type, node_id, _jdump(payload), now, now),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()
            assert row is not None
            return self._row_to_job(row)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, limit: int = 50, project_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if project_id:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE project_id = ? ORDER BY created_at DESC LIMIT ?",
                    (project_id, int(limit)),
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
        *,
        status: str | None = None,
        stage: str | None = None,
        progress: float | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        append_log: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Job not found: {job_id}")
            logs = _jload(row["logs_json"], [])
            if append_log is not None:
                entry = {
                    "ts": append_log.get("ts") or utc_now(),
                    "level": append_log.get("level", "info"),
                    "message": str(append_log.get("message", "")),
                }
                logs.append(entry)
                if len(logs) > 500:
                    logs = logs[-500:]
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, stage = ?, progress = ?, result_json = ?, error = ?, logs_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status if status is not None else row["status"],
                    stage if stage is not None else row["stage"],
                    float(progress) if progress is not None else float(row["progress"]),
                    _jdump(result) if result is not None else row["result_json"],
                    error if error is not None else row["error"],
                    _jdump(logs),
                    utc_now(),
                    job_id,
                ),
            )
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def get_settings(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
            return {row["key"]: _jload(row["value_json"], None) for row in rows}

    def set_setting(self, key: str, value: Any) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, _jdump(value), utc_now()),
            )
        return self.get_settings()

    # ------------------------------------------------------------------
    # V3 Covers (Persistent Parent Queue + Optimistic Versioning)
    # ------------------------------------------------------------------
    def _row_to_v3_cover(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "client_request_id": row["client_request_id"],
            "version": int(row["version"]),
            "title": row["title"],
            "input_mode": row["input_mode"],
            "detected_input_mode": row["detected_input_mode"],
            "auto_refine": bool(row["auto_refine"]),
            "model_id": row["model_id"],
            "preset": _jload(row["preset_json"], {}),
            "source_audio_path": row["source_audio_path"],
            "accompaniment_path": row["accompaniment_path"],
            "lyrics_text": row["lyrics_text"],
            "status": row["status"],
            "current_stage": row["current_stage"],
            "progress": float(row["progress"]),
            "stages": _jload(row["stages_json"], {}),
            "artifacts": _jload(row["artifacts_json"], {}),
            "diagnostics": _jload(row["diagnostics_json"], []),
            "decisions": _jload(row["decisions_json"], {}),
            "error": row["error"],
            "error_detail": _jload(row["error_detail_json"], {}),
            "logs": _jload(row["logs_json"], []),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_v3_cover_by_request_id(self, client_request_id: str) -> dict[str, Any] | None:
        if not client_request_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM v3_covers WHERE client_request_id = ?",
                (client_request_id,),
            ).fetchone()
            return self._row_to_v3_cover(row) if row else None

    def create_v3_cover(
        self,
        *,
        project_id: str,
        title: str,
        source_audio_path: str,
        model_id: str | None = None,
        input_mode: str = "auto",
        detected_input_mode: str = "",
        auto_refine: bool = True,
        preset: dict[str, Any] | None = None,
        accompaniment_path: str = "",
        lyrics_text: str = "",
        client_request_id: str | None = None,
        stages: dict[str, Any] | None = None,
        cover_id: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Create a V3 cover task, deduplicating by `client_request_id`.

        Returns `(cover_dict, created_new)`.
        """
        cid = cover_id or new_id("cov")
        req_id = (client_request_id or "").strip() or None
        now = utc_now()
        with self._lock, self._connect() as conn:
            if req_id:
                existing = conn.execute(
                    "SELECT * FROM v3_covers WHERE client_request_id = ?",
                    (req_id,),
                ).fetchone()
                if existing is not None:
                    return self._row_to_v3_cover(existing), False
            conn.execute(
                """
                INSERT INTO v3_covers (
                    id, project_id, client_request_id, version, title,
                    input_mode, detected_input_mode, auto_refine, model_id, preset_json,
                    source_audio_path, accompaniment_path, lyrics_text,
                    status, current_stage, progress, stages_json, artifacts_json,
                    diagnostics_json, decisions_json, error, error_detail_json, logs_json,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 'prepare', 0.0, ?, '{}', '[]', '{}', '', '{}', '[]', ?, ?)
                """,
                (
                    cid,
                    project_id,
                    req_id,
                    title.strip() or cid,
                    input_mode,
                    detected_input_mode,
                    1 if auto_refine else 0,
                    model_id,
                    _jdump(preset or {}),
                    source_audio_path,
                    accompaniment_path,
                    lyrics_text,
                    _jdump(stages or {}),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM v3_covers WHERE id = ?", (cid,)).fetchone()
            assert row is not None
            return self._row_to_v3_cover(row), True

    def get_v3_cover(self, cover_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM v3_covers WHERE id = ?", (cover_id,)).fetchone()
            return self._row_to_v3_cover(row) if row else None

    def list_v3_covers(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM v3_covers ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._row_to_v3_cover(r) for r in rows]

    def update_v3_cover(
        self,
        cover_id: str,
        *,
        reject_if_cancelled: bool = False,
        expected_version: int | None = None,
        expected_updated_at: str | None = None,
        expected_status: str | None = None,
        expected_project_score: dict[str, Any] | None = None,
        bump_version: bool = False,
        append_log: dict[str, Any] | None = None,
        project_score: dict[str, Any] | None = None,
        **fields: Any,
    ) -> dict[str, Any] | None:
        """Update V3 cover row (and optionally linked project score) in ONE atomic SQLite transaction.

        - When `reject_if_cancelled=True` and current status is `'cancelled'`, ignores the update
          and returns `None` (prevents late worker completion events from overwriting cancellation).
        - When `expected_version` is given and mismatches, raises `ValueError("version_conflict")`
          BEFORE modifying either `v3_covers` or `projects`.
        """
        mapping: dict[str, Any] = {
            "title": "title",
            "input_mode": "input_mode",
            "detected_input_mode": "detected_input_mode",
            "auto_refine": ("auto_refine", lambda v: 1 if v else 0),
            "model_id": "model_id",
            "preset": ("preset_json", _jdump),
            "source_audio_path": "source_audio_path",
            "accompaniment_path": "accompaniment_path",
            "lyrics_text": "lyrics_text",
            "status": "status",
            "current_stage": "current_stage",
            "progress": ("progress", float),
            "stages": ("stages_json", _jdump),
            "artifacts": ("artifacts_json", _jdump),
            "diagnostics": ("diagnostics_json", _jdump),
            "decisions": ("decisions_json", _jdump),
            "error": "error",
            "error_detail": ("error_detail_json", _jdump),
        }
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM v3_covers WHERE id = ?", (cover_id,)).fetchone()
            if row is None:
                raise KeyError(f"V3 cover not found: {cover_id}")
            if reject_if_cancelled and row["status"] == "cancelled":
                return None
            cur_ver = int(row["version"])
            if expected_updated_at is not None and row["updated_at"] != expected_updated_at:
                raise ValueError("version_conflict: cover changed while operation was running")
            if expected_status is not None and row["status"] != expected_status:
                raise ValueError("version_conflict: cover status changed")
            if expected_project_score is not None:
                proj_row = conn.execute("SELECT score_json FROM projects WHERE id = ?", (row["project_id"],)).fetchone()
                if proj_row is None or _jload(proj_row["score_json"], {}) != expected_project_score:
                    raise ValueError("version_conflict: project score changed")
            if expected_version is not None and cur_ver != int(expected_version):
                raise ValueError(f"version_conflict: expected={expected_version}, current={cur_ver}")

            sets: list[str] = []
            vals: list[Any] = []
            for k, v in fields.items():
                if k not in mapping:
                    continue
                col = mapping[k]
                if isinstance(col, tuple):
                    sets.append(f"{col[0]} = ?")
                    vals.append(col[1](v))
                else:
                    sets.append(f"{col} = ?")
                    vals.append(v)

            if append_log is not None:
                logs = _jload(row["logs_json"], [])
                logs.append(
                    {
                        "ts": append_log.get("ts") or utc_now(),
                        "level": append_log.get("level", "info"),
                        "message": str(append_log.get("message", "")),
                    }
                )
                if len(logs) > 300:
                    logs = logs[-300:]
                sets.append("logs_json = ?")
                vals.append(_jdump(logs))

            if bump_version:
                sets.append("version = ?")
                vals.append(cur_ver + 1)

            now = utc_now()
            sets.append("updated_at = ?")
            vals.append(now)

            if expected_version is not None:
                vals.extend([cover_id, int(expected_version)])
                cur = conn.execute(
                    f"UPDATE v3_covers SET {', '.join(sets)} WHERE id = ? AND version = ?",
                    vals,
                )
                if cur.rowcount == 0:
                    raise ValueError(f"version_conflict: expected={expected_version}, current={cur_ver}")
            else:
                vals.append(cover_id)
                conn.execute(f"UPDATE v3_covers SET {', '.join(sets)} WHERE id = ?", vals)

            if project_score is not None:
                conn.execute(
                    "UPDATE projects SET score_json = ?, updated_at = ? WHERE id = ?",
                    (_jdump(project_score), now, row["project_id"]),
                )

            updated = conn.execute("SELECT * FROM v3_covers WHERE id = ?", (cover_id,)).fetchone()
            assert updated is not None
            return self._row_to_v3_cover(updated)

    def delete_v3_cover(self, cover_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM v3_covers WHERE id = ?", (cover_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # V3 Model Presets & Stem Mappings
    # ------------------------------------------------------------------
    def get_v3_model_preset(self, model_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT preset_json FROM v3_model_presets WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            return _jload(row["preset_json"], {}) if row else {}

    def save_v3_model_preset(self, model_id: str, preset: dict[str, Any]) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO v3_model_presets (model_id, preset_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET preset_json = excluded.preset_json, updated_at = excluded.updated_at
                """,
                (model_id, _jdump(preset), utc_now()),
            )
        return self.get_v3_model_preset(model_id)

    def list_v3_stem_mappings(self) -> dict[str, dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT model_filename, mapping_json FROM v3_stem_mappings").fetchall()
            return {row["model_filename"]: _jload(row["mapping_json"], {}) for row in rows}

    def save_v3_stem_mapping(self, model_filename: str, mapping: dict[str, str]) -> dict[str, str]:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO v3_stem_mappings (model_filename, mapping_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(model_filename) DO UPDATE SET mapping_json = excluded.mapping_json, updated_at = excluded.updated_at
                """,
                (model_filename, _jdump(mapping), utc_now()),
            )
        return mapping

    # ------------------------------------------------------------------
    # V3.1 Q10 Local Curated Song Library (Versioned Stems + Isolated Voice Runs)
    # ------------------------------------------------------------------
    def _row_to_library_version(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "song_id": row["song_id"],
            "version": int(row["version"]),
            "source_audio_path": row["source_audio_path"],
            "lead_dry_path": row["lead_dry_path"],
            "lead_raw_path": row["lead_raw_path"],
            "backing_harmonies_path": row["backing_harmonies_path"],
            "instrumental_path": row["instrumental_path"],
            "musical_key": row["musical_key"],
            "timeline": _jload(row["timeline_json"], {}),
            "confirmed_lyrics": _jload(row["confirmed_lyrics_json"], []),
            "f0": _jload(row["f0_json"], {}),
            "score": _jload(row["score_json"], {}),
            "file_digests": _jload(row["file_digests_json"], {}),
            "source_cover_id": row["source_cover_id"],
            "note": row["note"],
            "created_at": row["created_at"],
        }

    def _row_to_voice_run(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "song_id": row["song_id"],
            "song_version": int(row["song_version"]),
            "model_id": row["model_id"],
            "model_name": row["model_name"],
            "cover_id": row["cover_id"],
            "output_path": row["output_path"],
            "created_at": row["created_at"],
        }

    def _hydrate_library_song(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        sid = row["id"]
        ver_rows = conn.execute(
            "SELECT * FROM v3_song_library_versions WHERE song_id = ? ORDER BY version DESC",
            (sid,),
        ).fetchall()
        versions = [self._row_to_library_version(r) for r in ver_rows]
        active_ver = int(row["active_version"])
        cur_ver = next((v for v in versions if v["version"] == active_ver), versions[0] if versions else None)
        run_rows = conn.execute(
            "SELECT * FROM v3_song_voice_runs WHERE song_id = ? ORDER BY created_at DESC",
            (sid,),
        ).fetchall()
        voice_runs = [self._row_to_voice_run(r) for r in run_rows]
        return {
            "id": sid,
            "title": row["title"],
            "source_origin": row["source_origin"],
            "license_note": row["license_note"],
            "musical_key": row["musical_key"],
            "active_version": active_ver,
            "current_version": cur_ver,
            "versions": versions,
            "voice_runs": voice_runs,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_song_library_entry(
        self,
        *,
        title: str,
        source_origin: str = "local_authorized",
        license_note: str = "",
        musical_key: str = "",
        source_audio_path: str = "",
        lead_dry_path: str = "",
        lead_raw_path: str = "",
        backing_harmonies_path: str = "",
        instrumental_path: str = "",
        timeline: dict[str, Any] | None = None,
        confirmed_lyrics: list[dict[str, Any]] | None = None,
        f0: dict[str, Any] | None = None,
        score: dict[str, Any] | None = None,
        file_digests: dict[str, Any] | None = None,
        source_cover_id: str = "",
        note: str = "初始入库",
    ) -> dict[str, Any]:
        sid = new_id("lib")
        vid = new_id("libv")
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO v3_song_library (
                    id, title, source_origin, license_note, musical_key, active_version, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (sid, title.strip() or sid, source_origin, license_note, musical_key, now, now),
            )
            conn.execute(
                """
                INSERT INTO v3_song_library_versions (
                    id, song_id, version, source_audio_path, lead_dry_path, lead_raw_path,
                    backing_harmonies_path, instrumental_path, musical_key,
                    timeline_json, confirmed_lyrics_json, f0_json, score_json, file_digests_json,
                    source_cover_id, note, created_at
                )
                VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    vid,
                    sid,
                    source_audio_path,
                    lead_dry_path,
                    lead_raw_path,
                    backing_harmonies_path,
                    instrumental_path,
                    musical_key,
                    _jdump(timeline or {}),
                    _jdump(confirmed_lyrics or []),
                    _jdump(f0 or {}),
                    _jdump(score or {}),
                    _jdump(file_digests or {}),
                    source_cover_id,
                    note,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM v3_song_library WHERE id = ?", (sid,)).fetchone()
            assert row is not None
            return self._hydrate_library_song(conn, row)

    def get_song_library_entry(self, song_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM v3_song_library WHERE id = ?", (song_id,)).fetchone()
            return self._hydrate_library_song(conn, row) if row else None

    def list_song_library_entries(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM v3_song_library ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._hydrate_library_song(conn, r) for r in rows]

    def add_song_library_version(
        self,
        song_id: str,
        *,
        source_audio_path: str | None = None,
        lead_dry_path: str | None = None,
        lead_raw_path: str | None = None,
        backing_harmonies_path: str | None = None,
        instrumental_path: str | None = None,
        musical_key: str | None = None,
        timeline: dict[str, Any] | None = None,
        confirmed_lyrics: list[dict[str, Any]] | None = None,
        f0: dict[str, Any] | None = None,
        score: dict[str, Any] | None = None,
        file_digests: dict[str, Any] | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            s_row = conn.execute("SELECT * FROM v3_song_library WHERE id = ?", (song_id,)).fetchone()
            if s_row is None:
                raise KeyError(f"Song library entry not found: {song_id}")
            cur_v_row = conn.execute(
                "SELECT * FROM v3_song_library_versions WHERE song_id = ? AND version = ?",
                (song_id, int(s_row["active_version"])),
            ).fetchone()
            max_v_row = conn.execute(
                "SELECT MAX(version) AS mv FROM v3_song_library_versions WHERE song_id = ?",
                (song_id,),
            ).fetchone()
            next_ver = int((max_v_row["mv"] or 0)) + 1
            base = self._row_to_library_version(cur_v_row) if cur_v_row else {}
            now = utc_now()
            vid = new_id("libv")
            eff_key = musical_key if musical_key is not None else str(base.get("musical_key") or s_row["musical_key"])
            conn.execute(
                """
                INSERT INTO v3_song_library_versions (
                    id, song_id, version, source_audio_path, lead_dry_path, lead_raw_path,
                    backing_harmonies_path, instrumental_path, musical_key,
                    timeline_json, confirmed_lyrics_json, f0_json, score_json, file_digests_json,
                    source_cover_id, note, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    vid,
                    song_id,
                    next_ver,
                    source_audio_path if source_audio_path is not None else str(base.get("source_audio_path") or ""),
                    lead_dry_path if lead_dry_path is not None else str(base.get("lead_dry_path") or ""),
                    lead_raw_path if lead_raw_path is not None else str(base.get("lead_raw_path") or ""),
                    backing_harmonies_path if backing_harmonies_path is not None else str(base.get("backing_harmonies_path") or ""),
                    instrumental_path if instrumental_path is not None else str(base.get("instrumental_path") or ""),
                    eff_key,
                    _jdump(timeline if timeline is not None else (base.get("timeline") or {})),
                    _jdump(confirmed_lyrics if confirmed_lyrics is not None else (base.get("confirmed_lyrics") or [])),
                    _jdump(f0 if f0 is not None else (base.get("f0") or {})),
                    _jdump(score if score is not None else (base.get("score") or {})),
                    _jdump(file_digests if file_digests is not None else (base.get("file_digests") or {})),
                    str(base.get("source_cover_id") or ""),
                    note,
                    now,
                ),
            )
            conn.execute(
                "UPDATE v3_song_library SET active_version = ?, musical_key = ?, updated_at = ? WHERE id = ?",
                (next_ver, eff_key, now, song_id),
            )
            updated = conn.execute("SELECT * FROM v3_song_library WHERE id = ?", (song_id,)).fetchone()
            assert updated is not None
            return self._hydrate_library_song(conn, updated)

    def rollback_song_library_version(self, song_id: str, target_version: int) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            ver_row = conn.execute(
                "SELECT * FROM v3_song_library_versions WHERE song_id = ? AND version = ?",
                (song_id, int(target_version)),
            ).fetchone()
            if ver_row is None:
                raise KeyError(f"Song library version not found: {song_id} v{target_version}")
            conn.execute(
                "UPDATE v3_song_library SET active_version = ?, musical_key = ?, updated_at = ? WHERE id = ?",
                (int(target_version), ver_row["musical_key"], utc_now(), song_id),
            )
            updated = conn.execute("SELECT * FROM v3_song_library WHERE id = ?", (song_id,)).fetchone()
            assert updated is not None
            return self._hydrate_library_song(conn, updated)

    def record_song_voice_run(
        self,
        *,
        song_id: str,
        song_version: int,
        model_id: str | None,
        model_name: str,
        cover_id: str,
        output_path: str = "",
    ) -> dict[str, Any]:
        rid = new_id("vrun")
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO v3_song_voice_runs (
                    id, song_id, song_version, model_id, model_name, cover_id, output_path, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (rid, song_id, int(song_version), model_id, model_name, cover_id, output_path, now),
            )
            row = conn.execute("SELECT * FROM v3_song_voice_runs WHERE id = ?", (rid,)).fetchone()
            assert row is not None
            return self._row_to_voice_run(row)

    def delete_song_library_entry(self, song_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM v3_song_library WHERE id = ?", (song_id,))
            return cur.rowcount > 0


