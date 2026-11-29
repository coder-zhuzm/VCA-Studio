"""VCA-Studio V2 FastAPI control plane server.

Provides:
  - REST APIs for compute nodes, datasets, models, projects, jobs
  - WebSocket real-time job progress/log streaming (/ws/jobs, /ws/jobs/{job_id})
  - HTTP Range (206 Partial Content) streaming audio endpoints (Red Line #3)
  - Decoupled background execution via app/dispatchers/ (Red Line #10)
"""

from __future__ import annotations

import asyncio
import mimetypes
import re
import shutil
import threading
from pathlib import Path
from typing import Any, Iterator

from fastapi import (
    Body,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import config
from app.db.repo import SQLiteRepo
from app.dispatchers.base import ComputeDispatcher, create_dispatcher

_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
_ALLOWED_AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac", ".mid", ".midi"}


# ---------------------------------------------------------------------------
# WebSocket Job Progress Broadcaster
# ---------------------------------------------------------------------------
class JobBroadcaster:
    def __init__(self) -> None:
        self._global_clients: set[WebSocket] = set()
        self._job_clients: dict[str, set[WebSocket]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket, job_id: str | None = None) -> None:
        await ws.accept()
        self._loop = asyncio.get_running_loop()
        if job_id:
            self._job_clients.setdefault(job_id, set()).add(ws)
        else:
            self._global_clients.add(ws)

    def disconnect(self, ws: WebSocket, job_id: str | None = None) -> None:
        if job_id:
            s = self._job_clients.get(job_id)
            if s:
                s.discard(ws)
                if not s:
                    self._job_clients.pop(job_id, None)
        else:
            self._global_clients.discard(ws)

    async def _send_all(self, job_id: str, payload: dict[str, Any]) -> None:
        targets = list(self._global_clients) + list(self._job_clients.get(job_id, set()))
        dead: list[tuple[WebSocket, str | None]] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append((ws, job_id if ws in self._job_clients.get(job_id, set()) else None))
        for ws, jid in dead:
            self.disconnect(ws, jid)

    def publish_threadsafe(self, job_id: str, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self._send_all(job_id, payload), loop)
        except RuntimeError:
            pass


# ---------------------------------------------------------------------------
# HTTP Range Streaming Helper (206 Partial Content)
# ---------------------------------------------------------------------------
def _iter_file_range(path: Path, start: int, length: int, chunk_size: int = 65536) -> Iterator[bytes]:
    with path.open("rb") as fh:
        fh.seek(start)
        remaining = length
        while remaining > 0:
            chunk = fh.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def build_range_response(path: Path, range_header: str | None) -> Response:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Audio file not found: {path.name}")
    file_size = path.stat().st_size
    content_type, _ = mimetypes.guess_type(str(path))
    if not content_type:
        content_type = "audio/wav" if path.suffix.lower() == ".wav" else "application/octet-stream"

    if not range_header:
        return StreamingResponse(
            _iter_file_range(path, 0, file_size),
            status_code=200,
            media_type=content_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
                "Cache-Control": "no-cache",
            },
        )

    match = _RANGE_RE.fullmatch(range_header.strip())
    if not match:
        raise HTTPException(status_code=416, detail="Invalid Range header")

    start_s, end_s = match.group(1), match.group(2)
    if start_s == "" and end_s == "":
        raise HTTPException(status_code=416, detail="Empty Range header")

    if start_s == "":
        # Suffix range: bytes=-500
        suffix = int(end_s)
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1

    if start >= file_size or start < 0 or end < start:
        return Response(
            status_code=416,
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    end = min(end, file_size - 1)
    content_length = end - start + 1
    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_length),
        "Cache-Control": "no-cache",
    }
    return StreamingResponse(
        _iter_file_range(path, start, content_length),
        status_code=206,
        media_type=content_type,
        headers=headers,
    )


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class NodeUpsertRequest(BaseModel):
    id: str | None = None
    name: str
    node_type: str
    config: dict[str, Any] = Field(default_factory=dict)
    is_active: bool = False


class DatasetCreateRequest(BaseModel):
    name: str


class DatasetTrainRequest(BaseModel):
    model_name: str = ""
    epochs: int = 250
    sample_rate: int = 48000
    save_every_epoch: int = 25
    batch_size: int | None = None
    pretrained_g_path: str = ""
    pretrained_d_path: str = ""
    node_id: str | None = None


class ModelCreateRequest(BaseModel):
    name: str
    checkpoint_path: str = ""
    index_path: str = ""
    sample_rate: int = 48000
    profile: dict[str, Any] = Field(default_factory=dict)
    dataset_id: str | None = None


class ProjectCreateRequest(BaseModel):
    name: str
    model_id: str | None = None
    source_audio_path: str = ""


class JobSubmitRequest(BaseModel):
    job_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    node_id: str | None = None
    project_id: str | None = None
    dataset_id: str | None = None


class ReflowPhraseRequest(BaseModel):
    phrase_id: str
    new_lyrics: str


class RenderPhrasesRequest(BaseModel):
    model_id: str | None = None
    phrase_ids: list[str] | None = None
    index_rate: float = 0.70
    protect: float = 0.33
    rms_mix_rate: float = 0.80
    node_id: str | None = None


class AutoMixRequest(BaseModel):
    loudness_preset: str = "streaming"  # "hot" (-10.5 LUFS) | "streaming" (-14.0 LUFS)
    harmony_mode: str = "auto"  # "auto" | "keep" | "mute" | "rvc"
    reverb_wet: float = 0.18
    vocal_gain_db: float = 0.0
    inst_gain_db: float = 0.0
    transpose_inst_semitones: int | None = None
    node_id: str | None = None


class DirectRvcRequest(BaseModel):
    model_id: str | None = None
    f0_up_key: float = 0.0
    index_rate: float = 0.70
    protect: float = 0.33
    filter_radius: int = 3
    rms_mix_rate: float = 0.80
    node_id: str | None = None


class SettingsUpdateRequest(BaseModel):
    yaohud_api_key: str | None = None


class TranscribeRequest(BaseModel):
    lyrics_text: str = ""
    node_id: str | None = None


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------
def create_app(db_path: Path | None = None, data_dir: Path | None = None) -> FastAPI:
    dirs = config.ensure_data_dirs(data_dir)
    resolved_db = Path(db_path) if db_path else (dirs["data"] / "vca_v2.sqlite3")
    repo = SQLiteRepo(resolved_db)
    hub = JobBroadcaster()
    active_dispatchers: dict[str, ComputeDispatcher] = {}
    dispatch_lock = threading.Lock()

    app = FastAPI(title=config.APP_TITLE, version=config.APP_VERSION)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose state for tests and introspection
    app.state.repo = repo
    app.state.dirs = dirs
    app.state.hub = hub

    def _run_job_async(
        *,
        job_type: str,
        payload: dict[str, Any],
        node_id: str | None = None,
        project_id: str | None = None,
        dataset_id: str | None = None,
        model_id: str | None = None,
        on_success: Any = None,
    ) -> dict[str, Any]:
        node = repo.get_compute_node(node_id) if node_id else repo.get_active_compute_node()
        if node is None:
            raise HTTPException(status_code=404, detail=f"Compute node not found: {node_id}")

        job = repo.create_job(
            job_type=job_type,
            payload=payload,
            node_id=node["id"],
            project_id=project_id,
            dataset_id=dataset_id,
            model_id=model_id,
        )
        job_id = job["id"]
        work_dir = dirs["jobs"] / job_id
        work_dir.mkdir(parents=True, exist_ok=True)
        dispatcher = create_dispatcher(node)

        def _progress(stage: str, progress: float, message: str, level: str = "info") -> None:
            updated = repo.update_job(
                job_id,
                status="running",
                stage=stage,
                progress=progress,
                append_log={"level": level, "message": message},
            )
            hub.publish_threadsafe(job_id, {"type": "job_update", "job": updated})

        def _worker_thread() -> None:
            with dispatch_lock:
                active_dispatchers[job_id] = dispatcher
            try:
                started = repo.update_job(
                    job_id,
                    status="running",
                    stage="starting",
                    progress=2.0,
                    append_log={"level": "info", "message": f"调度至节点 {node['name']} ({node['node_type']})"},
                )
                hub.publish_threadsafe(job_id, {"type": "job_update", "job": started})

                spec = {
                    "job_id": job_id,
                    "job_type": job_type,
                    "payload": payload,
                    "work_dir": str(work_dir),
                    "models_cache_dir": str(dirs["models_cache"]),
                    "device": str(node.get("config", {}).get("device") or "auto"),
                }
                result = dispatcher.submit(spec, progress_cb=_progress)
                ok = bool(result.get("ok"))
                status = str(result.get("status") or ("succeeded" if ok else "failed"))
                output = dict(result.get("output") or {})
                err = str(result.get("error") or "")

                if ok and on_success is not None:
                    try:
                        on_success(output)
                    except Exception as cb_exc:
                        ok = False
                        status = "failed"
                        err = f"Post-processing callback error: {cb_exc}"

                final_job = repo.update_job(
                    job_id,
                    status=status,
                    stage="done" if ok else status,
                    progress=100.0 if ok else (repo.get_job(job_id) or {}).get("progress", 0.0),
                    result=output,
                    error=err,
                    append_log={
                        "level": "info" if ok else "error",
                        "message": "任务执行完成" if ok else f"任务失败: {err}",
                    },
                )
                hub.publish_threadsafe(job_id, {"type": "job_update", "job": final_job})
            except Exception as exc:
                failed = repo.update_job(
                    job_id,
                    status="failed",
                    stage="failed",
                    error=str(exc),
                    append_log={"level": "error", "message": f"调度异常: {exc}"},
                )
                hub.publish_threadsafe(job_id, {"type": "job_update", "job": failed})
            finally:
                with dispatch_lock:
                    active_dispatchers.pop(job_id, None)

        thread = threading.Thread(target=_worker_thread, daemon=True, name=f"vca-job-{job_id}")
        thread.start()
        return job

    # ------------------------------------------------------------------
    # Health & Settings
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {
            "ok": True,
            "name": config.APP_NAME,
            "version": config.APP_VERSION,
            "data_dir": str(dirs["data"]),
            "db_journal_mode": repo.get_journal_mode(),
            "active_node": repo.get_active_compute_node(),
        }

    @app.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        raw = repo.get_settings()
        key = str(raw.get("yaohud_api_key") or "")
        preview = f"{key[:4]}***{key[-3:]}" if len(key) >= 8 else ("已配置" if key else "")
        return {
            "ok": True,
            "settings": {
                "has_yaohud_key": bool(key),
                "yaohud_key_preview": preview,
            },
        }

    @app.put("/api/settings")
    def api_update_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
        if req.yaohud_api_key is not None:
            repo.set_setting("yaohud_api_key", req.yaohud_api_key.strip())
        return api_get_settings()

    @app.get("/api/lyrics/search")
    def api_search_lyrics(
        q: str = Query(...),
        source: str = Query("auto"),
        api_key: str = Query(""),
    ) -> dict[str, Any]:
        from app.services.lyric_lookup import search_songs

        key = api_key.strip() or str(repo.get_settings().get("yaohud_api_key") or "")
        try:
            songs = search_songs(q, key, source=source)
            return {"ok": True, "songs": songs}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"歌词搜索接口异常: {exc}")

    @app.get("/api/lyrics/fetch")
    def api_fetch_lyrics(
        mid: str = Query(...),
        source: str = Query("qq"),
        api_key: str = Query(""),
    ) -> dict[str, Any]:
        from app.services.lyric_lookup import fetch_lrc

        key = api_key.strip() or str(repo.get_settings().get("yaohud_api_key") or "")
        try:
            res = fetch_lrc(mid, key, source=source)
            return {"ok": True, **res}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"歌词拉取失败: {exc}")

    # ------------------------------------------------------------------
    # Compute Nodes
    # ------------------------------------------------------------------
    @app.get("/api/nodes")
    def api_list_nodes() -> dict[str, Any]:
        return {"ok": True, "nodes": repo.list_compute_nodes()}

    @app.post("/api/nodes")
    def api_upsert_node(req: NodeUpsertRequest) -> dict[str, Any]:
        try:
            node = repo.upsert_compute_node(
                node_id=req.id,
                name=req.name,
                node_type=req.node_type,
                config=req.config,
                is_active=req.is_active,
            )
            return {"ok": True, "node": node}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/nodes/{node_id}/activate")
    def api_activate_node(node_id: str) -> dict[str, Any]:
        try:
            node = repo.set_active_compute_node(node_id)
            return {"ok": True, "node": node}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.delete("/api/nodes/{node_id}")
    def api_delete_node(node_id: str) -> dict[str, Any]:
        try:
            deleted = repo.delete_compute_node(node_id)
            if not deleted:
                raise HTTPException(status_code=404, detail="Compute node not found")
            return {"ok": True}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/nodes/{node_id}/health")
    def api_node_health(node_id: str) -> dict[str, Any]:
        node = repo.get_compute_node(node_id)
        if node is None:
            raise HTTPException(status_code=404, detail="Compute node not found")
        dispatcher = create_dispatcher(node)
        return dispatcher.health_check()

    # ------------------------------------------------------------------
    # Datasets & RVC Training
    # ------------------------------------------------------------------
    @app.get("/api/datasets")
    def api_list_datasets() -> dict[str, Any]:
        return {"ok": True, "datasets": repo.list_datasets()}

    @app.post("/api/datasets")
    def api_create_dataset(req: DatasetCreateRequest) -> dict[str, Any]:
        ds = repo.create_dataset(name=req.name)
        ds_dir = dirs["datasets"] / ds["id"]
        ds_dir.mkdir(parents=True, exist_ok=True)
        ds = repo.update_dataset(ds["id"], output_dir=str(ds_dir))
        return {"ok": True, "dataset": ds}

    @app.get("/api/datasets/{dataset_id}")
    def api_get_dataset(dataset_id: str) -> dict[str, Any]:
        ds = repo.get_dataset(dataset_id)
        if ds is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        return {"ok": True, "dataset": ds}

    @app.delete("/api/datasets/{dataset_id}")
    def api_delete_dataset(dataset_id: str) -> dict[str, Any]:
        if not repo.delete_dataset(dataset_id):
            raise HTTPException(status_code=404, detail="Dataset not found")
        return {"ok": True}

    @app.post("/api/datasets/{dataset_id}/upload")
    async def api_upload_dataset_file(
        dataset_id: str,
        tag: str = Form(...),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        if tag not in {"song_low", "song_mid", "song_high", "speech"}:
            raise HTTPException(status_code=400, detail=f"Invalid tag: {tag}")
        ds = repo.get_dataset(dataset_id)
        if ds is None:
            raise HTTPException(status_code=404, detail="Dataset not found")

        raw_dir = Path(ds["output_dir"] or (dirs["datasets"] / dataset_id)) / "raw" / tag
        raw_dir.mkdir(parents=True, exist_ok=True)
        filename = Path(file.filename or "audio.wav").name
        target = raw_dir / filename
        with target.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)

        files = list(ds["files"])
        files.append(
            {
                "filename": filename,
                "tag": tag,
                "path": str(target),
                "size_bytes": target.stat().st_size,
            }
        )
        updated = repo.update_dataset(dataset_id, files=files)
        return {"ok": True, "dataset": updated}

    @app.post("/api/datasets/{dataset_id}/qc")
    def api_run_dataset_qc(
        dataset_id: str,
        unlock_speech_cap: bool = Query(False),
        node_id: str | None = Query(None),
    ) -> dict[str, Any]:
        ds = repo.get_dataset(dataset_id)
        if ds is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        if not ds["files"]:
            raise HTTPException(status_code=400, detail="请先上传干声音频文件")

        out_dir = Path(ds["output_dir"] or (dirs["datasets"] / dataset_id)) / "cleaned"
        payload = {
            "dataset_id": dataset_id,
            "files": ds["files"],
            "output_dir": str(out_dir),
            "unlock_speech_cap": unlock_speech_cap,
        }

        def _on_qc_done(output: dict[str, Any]) -> None:
            repo.update_dataset(
                dataset_id,
                status="qc_ready",
                qc_report=output,
                total_song_sec=float(output.get("total_song_sec") or 0.0),
                total_speech_sec=float(output.get("total_speech_sec") or 0.0),
                speech_ratio=float(output.get("speech_ratio") or 0.0),
            )

        job = _run_job_async(
            job_type="dataset_qc",
            payload=payload,
            node_id=node_id,
            dataset_id=dataset_id,
            on_success=_on_qc_done,
        )
        return {"ok": True, "job": job}

    @app.post("/api/datasets/{dataset_id}/train")
    def api_train_dataset(dataset_id: str, req: DatasetTrainRequest) -> dict[str, Any]:
        ds = repo.get_dataset(dataset_id)
        if ds is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        model_name = req.model_name.strip() or f"{ds['name']}_48k"
        model = repo.create_model(
            name=model_name,
            sample_rate=req.sample_rate,
            dataset_id=dataset_id,
            status="training",
            profile=(ds.get("qc_report") or {}).get("model_profile") or {},
        )
        model_dir = dirs["models"] / model["id"]
        model_dir.mkdir(parents=True, exist_ok=True)
        cleaned_dir = Path(ds["output_dir"] or (dirs["datasets"] / dataset_id)) / "cleaned"
        payload = {
            "model_id": model["id"],
            "model_name": model_name,
            "dataset_dir": str(cleaned_dir),
            "output_dir": str(model_dir),
            "sample_rate": req.sample_rate,
            "epochs": req.epochs,
            "save_every_epoch": req.save_every_epoch,
            "batch_size": req.batch_size,
            "pretrained_g_path": req.pretrained_g_path,
            "pretrained_d_path": req.pretrained_d_path,
            "model_profile": (ds.get("qc_report") or {}).get("model_profile") or {},
        }

        def _on_train_done(output: dict[str, Any]) -> None:
            repo.update_model(
                model["id"],
                status="ready",
                checkpoint_path=str(output.get("checkpoint_path") or ""),
                index_path=str(output.get("index_path") or ""),
                profile=output.get("model_profile") or model["profile"],
            )

        job = _run_job_async(
            job_type="rvc_train",
            payload=payload,
            node_id=req.node_id,
            dataset_id=dataset_id,
            model_id=model["id"],
            on_success=_on_train_done,
        )
        return {"ok": True, "model": model, "job": job}

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    @app.get("/api/models")
    def api_list_models() -> dict[str, Any]:
        return {"ok": True, "models": repo.list_models()}

    @app.post("/api/models")
    def api_create_model(req: ModelCreateRequest) -> dict[str, Any]:
        model = repo.create_model(
            name=req.name,
            checkpoint_path=req.checkpoint_path,
            index_path=req.index_path,
            sample_rate=req.sample_rate,
            profile=req.profile,
            dataset_id=req.dataset_id,
        )
        return {"ok": True, "model": model}

    @app.post("/api/models/import_files")
    async def api_import_model_files(
        name: str = Form(...),
        sample_rate: int = Form(48000),
        checkpoint: UploadFile = File(...),
        index_file: UploadFile | None = File(None),
    ) -> dict[str, Any]:
        safe_name = re.sub(r'[\\/:*?"<>|]+', "_", name.strip()) or "imported_model"
        target_dir = dirs["models"] / f"{safe_name}_{int(asyncio.get_event_loop().time())}"
        target_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dest = target_dir / (Path(checkpoint.filename or f"{safe_name}.pth").name)
        with ckpt_dest.open("wb") as fh:
            shutil.copyfileobj(checkpoint.file, fh)
        idx_dest_str = ""
        if index_file is not None and index_file.filename:
            idx_dest = target_dir / Path(index_file.filename).name
            with idx_dest.open("wb") as fh:
                shutil.copyfileobj(index_file.file, fh)
            idx_dest_str = str(idx_dest)
        model = repo.create_model(
            name=name.strip(),
            checkpoint_path=str(ckpt_dest),
            index_path=idx_dest_str,
            sample_rate=int(sample_rate),
            status="ready",
        )
        return {"ok": True, "model": model}

    @app.post("/api/models/{model_id}/default")
    def api_set_default_model(model_id: str) -> dict[str, Any]:
        try:
            model = repo.set_default_model(model_id)
            return {"ok": True, "model": model}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.delete("/api/models/{model_id}")
    def api_delete_model(model_id: str) -> dict[str, Any]:
        if not repo.delete_model(model_id):
            raise HTTPException(status_code=404, detail="Model not found")
        return {"ok": True}

    # ------------------------------------------------------------------
    # Projects, Score Reflow, MIDI Bridge, SVS Render, Auto Mix
    # ------------------------------------------------------------------
    @app.get("/api/projects")
    def api_list_projects() -> dict[str, Any]:
        return {"ok": True, "projects": repo.list_projects()}

    @app.post("/api/projects")
    def api_create_project(req: ProjectCreateRequest) -> dict[str, Any]:
        proj = repo.create_project(
            name=req.name,
            model_id=req.model_id,
            source_audio_path=req.source_audio_path,
        )
        proj_dir = dirs["projects"] / proj["id"]
        proj_dir.mkdir(parents=True, exist_ok=True)
        proj = repo.update_project(proj["id"], project_dir=str(proj_dir))
        return {"ok": True, "project": proj}

    @app.get("/api/projects/{project_id}")
    def api_get_project(project_id: str) -> dict[str, Any]:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        return {"ok": True, "project": proj}

    @app.delete("/api/projects/{project_id}")
    def api_delete_project(project_id: str) -> dict[str, Any]:
        if not repo.delete_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        return {"ok": True}

    @app.post("/api/projects/{project_id}/upload_source")
    async def api_upload_project_source(project_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        proj_dir = Path(proj["project_dir"] or (dirs["projects"] / project_id))
        proj_dir.mkdir(parents=True, exist_ok=True)
        filename = Path(file.filename or "source.wav").name
        target = proj_dir / f"source_{filename}"
        with target.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        updated = repo.update_project(project_id, source_audio_path=str(target), status="source_ready")
        return {"ok": True, "project": updated}

    @app.post("/api/projects/{project_id}/upload_stem")
    async def api_upload_project_stem(
        project_id: str,
        kind: str = Form(...),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        allowed = {"lead_dry", "instrumental", "backing_harmonies", "ace_guide_vocal"}
        if kind not in allowed:
            raise HTTPException(status_code=400, detail=f"不支持的分轨类型: {kind}")
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        stems_dir = Path(proj["project_dir"] or (dirs["projects"] / project_id)) / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        ext = Path(file.filename or "stem.wav").suffix.lower() or ".wav"
        target = stems_dir / f"{kind}{ext}"
        with target.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        stems = dict(proj.get("stems") or {})
        stems[kind] = str(target)
        updated = repo.update_project(project_id, stems=stems, status="separated")
        return {"ok": True, "project": updated, "path": str(target)}

    @app.post("/api/projects/{project_id}/separate")
    def api_separate_project(project_id: str, node_id: str | None = Query(None)) -> dict[str, Any]:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        if not proj["source_audio_path"]:
            raise HTTPException(status_code=400, detail="请先上传原曲音频")
        stems_dir = Path(proj["project_dir"]) / "stems"
        payload = {
            "input_path": proj["source_audio_path"],
            "output_dir": str(stems_dir),
        }

        def _on_sep_done(output: dict[str, Any]) -> None:
            repo.update_project(project_id, stems=output, status="separated")

        job = _run_job_async(
            job_type="separate",
            payload=payload,
            node_id=node_id,
            project_id=project_id,
            on_success=_on_sep_done,
        )
        return {"ok": True, "job": job}

    @app.post("/api/projects/{project_id}/transcribe")
    def api_transcribe_project(
        project_id: str,
        lyrics_text: str = Query(""),
        node_id: str | None = Query(None),
        body: TranscribeRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        stems = proj.get("stems") or {}
        vocal_path = stems.get("lead_dry") or stems.get("vocals_all") or proj["source_audio_path"]
        if not vocal_path:
            raise HTTPException(status_code=400, detail="缺少人声干声，请先上传原曲或执行三段分离")
        effective_lyrics = (body.lyrics_text if body and body.lyrics_text else lyrics_text) or ""
        effective_node = (body.node_id if body and body.node_id else node_id)
        score_path = Path(proj["project_dir"]) / "score.json"
        payload = {
            "vocal_path": vocal_path,
            "lyrics_text": effective_lyrics,
            "output_score_path": str(score_path),
        }

        def _on_done(output: dict[str, Any]) -> None:
            score_data = output.get("score") or {}
            repo.update_project(project_id, score=score_data, status="transcribed")

        job = _run_job_async(
            job_type="transcribe_score",
            payload=payload,
            node_id=effective_node,
            project_id=project_id,
            on_success=_on_done,
        )
        return {"ok": True, "job": job}

    @app.get("/api/projects/{project_id}/pitch_advice")
    def api_pitch_advice(project_id: str, model_id: str | None = Query(None)) -> dict[str, Any]:
        from app.services.pitch_advisor import advise_pitch_shift

        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        mid = model_id or proj.get("model_id")
        model = repo.get_model(mid) if mid else None
        score = proj.get("score") or {}
        advice = advise_pitch_shift(
            model_profile=(model or {}).get("profile") or {},
            score=score,
        )
        return {"ok": True, "advice": advice}

    @app.get("/api/projects/{project_id}/score")
    def api_get_score(project_id: str) -> dict[str, Any]:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        return {"ok": True, "score": proj.get("score") or {}}

    @app.put("/api/projects/{project_id}/score")
    def api_put_score(project_id: str, score: dict[str, Any]) -> dict[str, Any]:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        updated = repo.update_project(project_id, score=score)
        return {"ok": True, "score": updated["score"]}

    @app.post("/api/projects/{project_id}/score/reflow")
    def api_reflow_phrase(project_id: str, req: ReflowPhraseRequest) -> dict[str, Any]:
        from app.services.score_reflow import reflow_score_phrase

        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        score = dict(proj.get("score") or {})
        updated_score, warnings = reflow_score_phrase(score, req.phrase_id, req.new_lyrics)
        repo.update_project(project_id, score=updated_score)
        return {"ok": True, "score": updated_score, "warnings": warnings}

    @app.post("/api/projects/{project_id}/export_midi")
    def api_export_midi(project_id: str) -> dict[str, Any]:
        from app.services.midi_io import export_score_to_midi

        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        score = proj.get("score") or {}
        if not score.get("phrases"):
            raise HTTPException(status_code=400, detail="当前项目尚未生成乐谱")
        ace_dir = Path(proj["project_dir"]) / "ace_bridge"
        ace_dir.mkdir(parents=True, exist_ok=True)
        midi_path = ace_dir / f"{proj['id']}_ace.mid"
        export_score_to_midi(score, midi_path)
        return {"ok": True, "midi_path": str(midi_path), "ace_dir": str(ace_dir)}

    @app.get("/api/projects/{project_id}/download_midi")
    def api_download_midi(project_id: str) -> FileResponse:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        midi_path = Path(proj["project_dir"]) / "ace_bridge" / f"{proj['id']}_ace.mid"
        if not midi_path.is_file():
            from app.services.midi_io import export_score_to_midi

            midi_path.parent.mkdir(parents=True, exist_ok=True)
            export_score_to_midi(proj.get("score") or {}, midi_path)
        return FileResponse(str(midi_path), media_type="audio/midi", filename=midi_path.name)

    @app.post("/api/projects/{project_id}/import_midi")
    async def api_import_midi(project_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        from app.services.midi_io import import_midi_to_score

        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        ace_dir = Path(proj["project_dir"]) / "ace_bridge"
        ace_dir.mkdir(parents=True, exist_ok=True)
        target = ace_dir / Path(file.filename or "imported.mid").name
        with target.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        new_score = import_midi_to_score(target, base_score=proj.get("score") or None)
        repo.update_project(project_id, score=new_score)
        return {"ok": True, "score": new_score}

    @app.post("/api/projects/{project_id}/import_ace_vocal")
    async def api_import_ace_vocal(project_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        ace_dir = Path(proj["project_dir"]) / "ace_bridge"
        ace_dir.mkdir(parents=True, exist_ok=True)
        target = ace_dir / f"ace_vocal_{Path(file.filename or 'vocal.wav').name}"
        with target.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        stems = dict(proj.get("stems") or {})
        stems["ace_guide_vocal"] = str(target)
        updated = repo.update_project(project_id, stems=stems)
        return {"ok": True, "project": updated, "ace_guide_vocal": str(target)}

    @app.post("/api/projects/{project_id}/render_phrases")
    def api_render_phrases(project_id: str, req: RenderPhrasesRequest) -> dict[str, Any]:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        mid = req.model_id or proj.get("model_id")
        model = repo.get_model(mid) if mid else None
        stems = proj.get("stems") or {}
        cache_dir = Path(proj["project_dir"]) / "phrase_caches"
        output_vocal = Path(proj["project_dir"]) / "rendered_lead_vocal.wav"
        payload = {
            "score": proj.get("score") or {},
            "phrase_ids": req.phrase_ids,
            "cache_dir": str(cache_dir),
            "output_vocal_path": str(output_vocal),
            "reference_vocal_path": stems.get("ace_guide_vocal") or stems.get("lead_dry") or "",
            "model_id": (model or {}).get("id") or "",
            "rvc_checkpoint_path": (model or {}).get("checkpoint_path") or "",
            "rvc_index_path": (model or {}).get("index_path") or "",
            "index_rate": req.index_rate,
            "protect": req.protect,
            "rms_mix_rate": req.rms_mix_rate,
        }

        def _on_done(output: dict[str, Any]) -> None:
            new_stems = dict(proj.get("stems") or {})
            if output.get("output_vocal_path"):
                new_stems["rendered_lead_vocal"] = output["output_vocal_path"]
            updated_score = output.get("score") or proj.get("score") or {}
            repo.update_project(project_id, stems=new_stems, score=updated_score, status="rendered")

        job = _run_job_async(
            job_type="svs_render",
            payload=payload,
            node_id=req.node_id,
            project_id=project_id,
            model_id=mid,
            on_success=_on_done,
        )
        return {"ok": True, "job": job}

    @app.post("/api/projects/{project_id}/rvc_convert")
    def api_direct_rvc_convert(project_id: str, req: DirectRvcRequest) -> dict[str, Any]:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        stems = proj.get("stems") or {}
        vocal_in = stems.get("ace_guide_vocal") or stems.get("lead_dry") or stems.get("vocals_all") or ""
        if not vocal_in:
            raise HTTPException(status_code=400, detail="请先执行三段分离或导入干声后再进行 RVC 换声")
        mid = req.model_id or proj.get("model_id")
        model = repo.get_model(mid) if mid else None
        if model is None:
            models = repo.list_models()
            model = next((m for m in models if m.get("is_default")), models[0] if models else None)
        if model is None or not model.get("checkpoint_path"):
            raise HTTPException(status_code=400, detail="请先选择或导入一个可用的 RVC 48k 歌手模型")
        out_vocal = Path(proj["project_dir"]) / "rendered_lead_vocal.wav"
        payload = {
            "input_path": vocal_in,
            "output_path": str(out_vocal),
            "checkpoint_path": model["checkpoint_path"],
            "index_path": model.get("index_path") or "",
            "f0_up_key": float(req.f0_up_key),
            "index_rate": float(req.index_rate),
            "protect": float(req.protect),
            "filter_radius": int(req.filter_radius),
            "rms_mix_rate": float(req.rms_mix_rate),
            "sample_rate": int(model.get("sample_rate") or 48000),
        }

        def _on_done(output: dict[str, Any]) -> None:
            new_stems = dict(proj.get("stems") or {})
            if output.get("output_path"):
                new_stems["rendered_lead_vocal"] = output["output_path"]
            repo.update_project(project_id, stems=new_stems, model_id=model["id"], status="rendered")

        job = _run_job_async(
            job_type="rvc_infer",
            payload=payload,
            node_id=req.node_id,
            project_id=project_id,
            model_id=model["id"],
            on_success=_on_done,
        )
        return {"ok": True, "job": job}

    @app.post("/api/projects/{project_id}/auto_mix")
    def api_auto_mix(project_id: str, req: AutoMixRequest) -> dict[str, Any]:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        stems = proj.get("stems") or {}
        score = proj.get("score") or {}
        vocal_path = (
            stems.get("rendered_lead_vocal")
            or stems.get("ace_guide_vocal")
            or stems.get("lead_dry")
            or ""
        )
        inst_path = stems.get("instrumental") or ""
        if not vocal_path:
            raise HTTPException(status_code=400, detail="缺少人声轨，请先在 Step 1 上传干声或 Step 2 完成换声")
        inst_shift = (
            int(req.transpose_inst_semitones)
            if req.transpose_inst_semitones is not None
            else int(score.get("transpose_inst_semitones") or 0)
        )
        out_path = Path(proj["project_dir"]) / "final_master.wav"
        payload = {
            "vocal_path": vocal_path,
            "instrumental_path": inst_path,
            "backing_harmonies_path": stems.get("backing_harmonies") or "",
            "output_path": str(out_path),
            "transpose_vocal_semitones": int(score.get("transpose_vocal_semitones") or 0),
            "transpose_inst_semitones": inst_shift,
            "loudness_preset": req.loudness_preset,
            "harmony_mode": req.harmony_mode,
            "reverb_wet": req.reverb_wet,
            "vocal_gain_db": req.vocal_gain_db,
            "inst_gain_db": req.inst_gain_db,
        }

        def _on_done(output: dict[str, Any]) -> None:
            repo.update_project(
                project_id,
                output_path=str(output.get("output_path") or out_path),
                mix_params=req.model_dump(),
                status="mixed",
            )

        job = _run_job_async(
            job_type="auto_mix",
            payload=payload,
            node_id=req.node_id,
            project_id=project_id,
            on_success=_on_done,
        )
        return {"ok": True, "job": job}

    # ------------------------------------------------------------------
    # Jobs & WebSocket
    # ------------------------------------------------------------------
    @app.get("/api/jobs")
    def api_list_jobs(limit: int = Query(50), project_id: str | None = Query(None)) -> dict[str, Any]:
        return {"ok": True, "jobs": repo.list_jobs(limit=limit, project_id=project_id)}

    @app.post("/api/jobs")
    def api_submit_job(req: JobSubmitRequest) -> dict[str, Any]:
        job = _run_job_async(
            job_type=req.job_type,
            payload=req.payload,
            node_id=req.node_id,
            project_id=req.project_id,
            dataset_id=req.dataset_id,
        )
        return {"ok": True, "job": job}

    @app.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str) -> dict[str, Any]:
        job = repo.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"ok": True, "job": job}

    @app.post("/api/jobs/{job_id}/cancel")
    def api_cancel_job(job_id: str) -> dict[str, Any]:
        with dispatch_lock:
            disp = active_dispatchers.get(job_id)
        if disp is not None:
            disp.cancel(job_id)
        job = repo.update_job(
            job_id,
            status="cancelled",
            stage="cancelled",
            append_log={"level": "warning", "message": "用户已取消任务"},
        )
        hub.publish_threadsafe(job_id, {"type": "job_update", "job": job})
        return {"ok": True, "job": job}

    @app.websocket("/ws/jobs")
    async def ws_all_jobs(ws: WebSocket) -> None:
        await hub.connect(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            hub.disconnect(ws)

    @app.websocket("/ws/jobs/{job_id}")
    async def ws_single_job(ws: WebSocket, job_id: str) -> None:
        await hub.connect(ws, job_id=job_id)
        existing = repo.get_job(job_id)
        if existing is not None:
            await ws.send_json({"type": "job_update", "job": existing})
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            hub.disconnect(ws, job_id=job_id)

    # ------------------------------------------------------------------
    # HTTP Range Audio Streaming (Red Line #3: NO Base64!)
    # ------------------------------------------------------------------
    @app.get("/api/audio/stream")
    def api_stream_audio(request: Request, path: str = Query(...)) -> Response:
        target = Path(path).expanduser().resolve()
        if target.suffix.lower() not in _ALLOWED_AUDIO_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported audio format: {target.suffix}")
        return build_range_response(target, request.headers.get("range"))

    @app.get("/api/projects/{project_id}/audio/phrase_orig")
    def api_stream_phrase_orig_audio(
        project_id: str,
        start: float = Query(..., ge=0.0),
        end: float = Query(..., gt=0.0),
    ) -> Response:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        stems = proj.get("stems") or {}
        src_p = stems.get("lead_dry") or stems.get("vocals_all") or proj.get("source_audio_path") or ""
        if not src_p or not Path(src_p).expanduser().is_file():
            raise HTTPException(status_code=404, detail="没有可试听的原唱干声轨")

        import io
        import soundfile as sf

        info = sf.info(src_p)
        sr = int(info.samplerate)
        s0 = max(0, int(round(max(0.0, start - 0.15) * sr)))
        s1 = min(int(info.frames), int(round((end + 0.15) * sr)))
        if s1 <= s0:
            raise HTTPException(status_code=400, detail="无效的时间区间")
        data, _ = sf.read(src_p, start=s0, stop=s1, dtype="float32")
        buf = io.BytesIO()
        sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
        return Response(
            content=buf.getvalue(),
            media_type="audio/wav",
            headers={"Cache-Control": "no-cache", "Accept-Ranges": "bytes"},
        )

    @app.get("/api/projects/{project_id}/audio/{kind}")
    def api_stream_project_audio(project_id: str, kind: str, request: Request) -> Response:
        proj = repo.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        stems = proj.get("stems") or {}
        if kind == "source":
            p = proj.get("source_audio_path") or ""
        elif kind == "final":
            p = proj.get("output_path") or ""
        else:
            p = stems.get(kind) or ""
        if not p:
            raise HTTPException(status_code=404, detail=f"Audio track '{kind}' not available")
        return build_range_response(Path(p).expanduser().resolve(), request.headers.get("range"))

    # Serve built React frontend if present
    if config.DIST_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(config.DIST_DIR), html=True), name="web_dist")

    return app

