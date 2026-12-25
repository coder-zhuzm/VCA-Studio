"""VCA-Studio V3 REST & WebSocket API routes (M2-01, M3-03, M4-01).

Cleanly isolated from V2 endpoints so V2 Workbench & Training remain 100% intact.
"""

from __future__ import annotations

import asyncio
import copy
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from vca_candidate import RESING, check_candidate, lyric_error, retry_params
from vca_trace import build_audio_checkpoint, is_diagnostics_trace_enabled, localize_first_fault

from app.db.repo import SQLiteRepo, utc_now
from app.services.offline_manifest import inspect_offline_capabilities, is_offline_mode
from app.services.separation_install import MODELS, SeparationInstaller
from app.services.v3_cover_orchestrator import (
    DEFAULT_V3_PRESET,
    V3CoverOrchestrator,
    compute_audio_peaks,
    detect_audio_input_mode,
    make_initial_stages,
)


class V3CoverBroadcaster:
    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._loop = asyncio.get_running_loop()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def _send_all(self, payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    def publish_threadsafe(self, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self._send_all(payload), loop)
        except RuntimeError:
            pass


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class V3CreateCoverRequest(BaseModel):
    source_audio_path: str
    title: str = ""
    input_mode: str = "auto"  # "auto" | "dry_vocal" | "full_song"
    auto_refine: bool = True
    model_id: str | None = None
    preset: dict[str, Any] = Field(default_factory=dict)
    accompaniment_path: str = ""
    lyrics_text: str = ""
    client_request_id: str | None = None
    save_model_preset: bool = True


class V3SelectTracksRequest(BaseModel):
    stage: str = "main"
    model_filename: str = ""
    mapping: dict[str, str] = Field(default_factory=dict)
    remember_mapping: bool = True


class V3PhraseDecisionRequest(BaseModel):
    phrase_id: str
    choice: str  # "A" | "B"
    expected_version: int | None = None
    action: str | None = None


class V3UndoDecisionRequest(BaseModel):
    expected_version: int | None = None


class V3ForceResingPhraseRequest(BaseModel):
    phrase_id: str
    action: Literal["resing_f0", "resing_midi", "rvc_retry", "clean_local"] = "resing_f0"
    new_lyrics: str | None = None
    expected_version: int | None = None


class V3ExportRequest(BaseModel):
    label: str = ""
    output_dir: str = ""
    rollback_version: int | None = None


class V3ModelPresetRequest(BaseModel):
    preset: dict[str, Any] = Field(default_factory=dict)


class V3PlaybackTraceRequest(BaseModel):
    phrase_id: str
    loaded_take_id: str = ""
    http_status: int | None = None
    media_error: str = ""
    fallback_to_a: bool = False
    fallback_reason: str = ""


def _attach_cover_view_fields(repo: SQLiteRepo, cover: dict[str, Any], include_score: bool = False) -> dict[str, Any]:
    out = copy.deepcopy(cover)
    model = repo.get_model(cover["model_id"]) if cover.get("model_id") else None
    out["model_name"] = (model or {}).get("name") or ""
    out["model_sample_rate"] = int((model or {}).get("sample_rate") or 48000)

    artifacts = out.get("artifacts") or {}
    out["playable_a"] = bool(artifacts.get("direct_vocal_a") and Path(artifacts["direct_vocal_a"]).is_file())
    out["playable_export"] = bool(artifacts.get("active_export_path") and Path(artifacts["active_export_path"]).is_file())

    diags = out.get("diagnostics") or []
    decisions_map = (out.get("decisions") or {}).get("phrases") or {}
    flagged = [d for d in diags if d.get("flagged")]
    pending_review = [d for d in flagged if str(d.get("phrase_id")) not in decisions_map]
    out["flagged_count"] = len(flagged)
    out["pending_review_count"] = len(pending_review)

    if include_score:
        proj = repo.get_project(cover["project_id"])
        out["score"] = (proj or {}).get("score") or {}
    return out


def _require_candidate(cover: dict, cand: dict, phrase: dict | None = None) -> None:
    """Never promote a missing, silent or truncated take, including legacy candidates."""
    if not cand.get("wav_path"):
        raise HTTPException(422, "本次未生成可用的候选 B，请保留直出 A。")
    if phrase and phrase.get("notes") and cand.get("action") in RESING:
        if reason := lyric_error(phrase):
            raise HTTPException(422, reason)
    timing = phrase if phrase and "start" in phrase and "end" in phrase else cand
    start = float(timing.get("start") or 0)
    duration = float(timing.get("end") or 0) - start
    ok, reason = check_candidate(Path(cand["wav_path"]), duration,
                                 (cover.get("artifacts") or {}).get("direct_vocal_a"), start)
    if not ok:
        raise HTTPException(422, f"{reason}，请保留直出 A 或重新生成。")


def register_v3_routes(
    app: FastAPI,
    *,
    repo: SQLiteRepo,
    dirs: dict[str, Path],
    build_range_response: Any,
    stage_runner: Any = None,
    auto_recover: bool = True,
) -> V3CoverOrchestrator:
    v3_hub = V3CoverBroadcaster()
    orchestrator = V3CoverOrchestrator(
        repo=repo,
        dirs=dirs,
        publish_fn=v3_hub.publish_threadsafe,
        stage_runner=stage_runner,
        auto_recover=auto_recover,
    )
    app.state.v3_orchestrator = orchestrator
    app.state.v3_hub = v3_hub

    router = APIRouter(prefix="/api/v3", tags=["v3"])

    @router.post("/covers/upload")
    async def api_v3_upload_audio(
        file: UploadFile = File(...),
        role: str = Form("source"),
    ) -> dict[str, Any]:
        staging_dir = dirs["data"] / "v3_uploads"
        staging_dir.mkdir(parents=True, exist_ok=True)
        orig_name = Path(file.filename or "audio.wav").name
        safe_prefix = uuid.uuid4().hex[:8]
        target = staging_dir / f"{safe_prefix}_{orig_name}"
        tmp_target = target.with_suffix(target.suffix + ".uploading")
        try:
            with tmp_target.open("wb") as fh:
                shutil.copyfileobj(file.file, fh)
            os.replace(str(tmp_target), str(target))
        finally:
            if tmp_target.exists():
                tmp_target.unlink(missing_ok=True)

        detection = detect_audio_input_mode(target) if role == "source" else None
        peaks = compute_audio_peaks(target, n_bins=120) if role == "source" else None
        return {
            "ok": True,
            "role": role,
            "path": str(target),
            "filename": orig_name,
            "detection": detection,
            "peaks": peaks,
        }

    @router.post("/covers/detect_input")
    def api_v3_detect_input(path: str = Query(...)) -> dict[str, Any]:
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"音频文件不存在: {p}")
        return {"ok": True, "detection": detect_audio_input_mode(p), "peaks": compute_audio_peaks(p, n_bins=120)}

    @router.post("/covers")
    def api_v3_create_cover(req: V3CreateCoverRequest) -> dict[str, Any]:
        if req.input_mode not in ("auto", "dry_vocal", "full_song"):
            raise HTTPException(status_code=400, detail=f"不支持的 input_mode: {req.input_mode}")

        # Idempotency check BEFORE creating a linked project
        if req.client_request_id:
            existing = repo.get_v3_cover_by_request_id(req.client_request_id.strip())
            if existing is not None:
                return {
                    "ok": True,
                    "deduplicated": True,
                    "project_id": existing["project_id"],
                    "cover": _attach_cover_view_fields(repo, existing),
                }

        src_path = Path(req.source_audio_path).expanduser().resolve()
        if not src_path.is_file():
            raise HTTPException(status_code=400, detail=f"输入音频文件不存在: {src_path}")

        # Resolve model (explicit -> default -> most recent)
        mid = req.model_id
        model = repo.get_model(mid) if mid else None
        if model is None and not mid:
            models = repo.list_models()
            model = next((m for m in models if m.get("is_default")), models[0] if models else None)
            mid = model["id"] if model else None
        elif mid and model is None:
            raise HTTPException(status_code=404, detail=f"未找到声音模型: {mid}")

        saved_preset = repo.get_v3_model_preset(mid) if mid else {}
        merged_preset = {**DEFAULT_V3_PRESET, **saved_preset, **(req.preset or {})}
        if mid and req.save_model_preset:
            repo.save_v3_model_preset(mid, merged_preset)

        detection = detect_audio_input_mode(src_path)
        clean_title = req.title.strip() or src_path.stem
        # Strip random 8-hex upload prefix if auto-derived from upload staging filename
        if not req.title.strip() and len(clean_title) > 9 and clean_title[8] == "_":
            try:
                int(clean_title[:8], 16)
                clean_title = clean_title[9:]
            except ValueError:
                pass

        proj_dir = dirs["projects"] / f"prj_{uuid.uuid4().hex[:12]}"
        proj_dir.mkdir(parents=True, exist_ok=True)
        proj = repo.create_project(
            name=clean_title,
            source_audio_path=str(src_path),
            model_id=mid,
            project_dir=str(proj_dir),
            project_id=proj_dir.name,
        )

        cover, created = repo.create_v3_cover(
            project_id=proj["id"],
            title=clean_title,
            source_audio_path=str(src_path),
            model_id=mid,
            input_mode=req.input_mode,
            detected_input_mode=detection["detected_mode"],
            auto_refine=bool(req.auto_refine),
            preset=merged_preset,
            accompaniment_path=req.accompaniment_path,
            lyrics_text=req.lyrics_text,
            client_request_id=req.client_request_id,
            stages=make_initial_stages(bool(req.auto_refine)),
        )
        if created:
            orchestrator.enqueue_cover(cover["id"])
        return {
            "ok": True,
            "deduplicated": not created,
            "project_id": cover["project_id"],
            "cover": _attach_cover_view_fields(repo, cover),
        }

    @router.get("/covers")
    def api_v3_list_covers(limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
        covers = [_attach_cover_view_fields(repo, c) for c in repo.list_v3_covers(limit=limit)]
        return {"ok": True, "covers": covers}

    @router.get("/covers/{cover_id}")
    def api_v3_get_cover(cover_id: str) -> dict[str, Any]:
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        return {"ok": True, "cover": _attach_cover_view_fields(repo, cov, include_score=True)}

    @router.post("/covers/{cover_id}/cancel")
    def api_v3_cancel_cover(cover_id: str) -> dict[str, Any]:
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        updated = orchestrator.cancel_cover(cover_id)
        return {"ok": True, "cover": _attach_cover_view_fields(repo, updated)}

    @router.post("/covers/{cover_id}/retry")
    def api_v3_retry_cover(cover_id: str) -> dict[str, Any]:
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        updated = orchestrator.retry_cover(cover_id)
        return {"ok": True, "cover": _attach_cover_view_fields(repo, updated)}

    @router.post("/covers/{cover_id}/select_tracks")
    def api_v3_select_tracks(cover_id: str, req: V3SelectTracksRequest) -> dict[str, Any]:
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        key = req.model_filename.strip() or req.stage.strip()
        if req.remember_mapping and key and req.mapping:
            repo.save_v3_stem_mapping(key, req.mapping)
        updated = orchestrator.retry_cover(cover_id)
        return {"ok": True, "cover": _attach_cover_view_fields(repo, updated)}

    @router.post("/covers/{cover_id}/decisions")
    def api_v3_set_decision(cover_id: str, req: V3PhraseDecisionRequest) -> dict[str, Any]:
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        choice = req.choice.strip().upper()
        if choice not in ("A", "B"):
            raise HTTPException(status_code=400, detail="choice 必须为 'A' 或 'B'")

        decisions = copy.deepcopy(cov.get("decisions") or {})
        phrases_map = dict(decisions.get("phrases") or {})
        undo_stack = list(decisions.get("undo_stack") or [])

        prev_entry = copy.deepcopy(phrases_map.get(req.phrase_id))
        undo_stack.append({"phrase_id": req.phrase_id, "previous": prev_entry, "ts": utc_now()})
        if len(undo_stack) > 100:
            undo_stack = undo_stack[-100:]

        cand_manifest = (cov.get("artifacts") or {}).get("candidate_manifest") or {}
        cand_info = cand_manifest.get(req.phrase_id) or {}
        if choice == "B":
            project = repo.get_project(cov["project_id"]) or {}
            phrases = (project.get("score") or {}).get("phrases") or []
            _require_candidate(cov, cand_info, next((p for p in phrases if p.get("id") == req.phrase_id), None))
        phrases_map[req.phrase_id] = {
            "choice": choice,
            "action": req.action or cand_info.get("action") or ("keep_direct" if choice == "A" else "resing_f0"),
            "candidate_wav": cand_info.get("wav_path", "") if choice == "B" else "",
            "updated_at": utc_now(),
        }
        decisions["phrases"] = phrases_map
        decisions["undo_stack"] = undo_stack

        # Keep user_action synced on linked project score so auto suggestions never override user choice
        proj = repo.get_project(cov["project_id"])
        if proj and isinstance(proj.get("score"), dict):
            sc = copy.deepcopy(proj["score"])
            for p in sc.get("phrases") or []:
                if str(p.get("id")) == req.phrase_id:
                    p["user_action"] = "keep_direct" if choice == "A" else phrases_map[req.phrase_id]["action"]
            repo.update_project(cov["project_id"], score=sc)

        try:
            updated = repo.update_v3_cover(
                cover_id,
                expected_version=req.expected_version,
                bump_version=True,
                decisions=decisions,
                append_log={"level": "info", "message": f"乐句 {req.phrase_id} 已采用 {choice} 版"},
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        assert updated is not None
        v3_hub.publish_threadsafe({"type": "v3_cover_update", "cover": _attach_cover_view_fields(repo, updated)})
        return {"ok": True, "cover": _attach_cover_view_fields(repo, updated, include_score=True)}

    @router.post("/covers/{cover_id}/undo")
    def api_v3_undo_decision(cover_id: str, req: V3UndoDecisionRequest) -> dict[str, Any]:
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        decisions = copy.deepcopy(cov.get("decisions") or {})
        undo_stack = list(decisions.get("undo_stack") or [])
        if not undo_stack:
            return {"ok": True, "undone": False, "cover": _attach_cover_view_fields(repo, cov, include_score=True)}

        last = undo_stack.pop()
        pid = str(last["phrase_id"])
        phrases_map = dict(decisions.get("phrases") or {})
        if last.get("previous") is None:
            phrases_map.pop(pid, None)
        else:
            phrases_map[pid] = last["previous"]
        decisions["phrases"] = phrases_map
        decisions["undo_stack"] = undo_stack

        try:
            updated = repo.update_v3_cover(
                cover_id,
                expected_version=req.expected_version,
                bump_version=True,
                decisions=decisions,
                append_log={"level": "info", "message": f"撤销乐句 {pid} 的上次选择"},
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        assert updated is not None
        v3_hub.publish_threadsafe({"type": "v3_cover_update", "cover": _attach_cover_view_fields(repo, updated)})
        return {"ok": True, "undone": True, "cover": _attach_cover_view_fields(repo, updated, include_score=True)}

    @router.post("/covers/{cover_id}/resing_phrase")
    def api_v3_force_resing_phrase(cover_id: str, req: V3ForceResingPhraseRequest) -> dict[str, Any]:
        """Force-generate candidate B for ANY phrase (even with unchanged lyrics/pitch) without touching A."""
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        proj = repo.get_project(cov["project_id"])
        if proj is None or not (proj.get("score") or {}).get("phrases"):
            raise HTTPException(status_code=400, detail="当前任务尚未生成乐句信息，无法单句重唱")

        score = copy.deepcopy(proj["score"])
        target_phrase = next((p for p in score["phrases"] if str(p.get("id")) == req.phrase_id), None)
        if target_phrase is None:
            raise HTTPException(status_code=404, detail=f"未找到乐句: {req.phrase_id}")

        if req.expected_version is not None and req.expected_version != cov["version"]:
            raise HTTPException(409, "任务已更新，请刷新后重试。")
        if req.new_lyrics is not None:
            if req.action not in RESING or not req.new_lyrics.strip():
                raise HTTPException(422, "改词时请选择 SoulX 并填写完整歌词。")
            from app.services.score_reflow import reflow_score_phrase

            score, _ = reflow_score_phrase(score, req.phrase_id, req.new_lyrics.strip())
            target_phrase = next(p for p in score["phrases"] if str(p.get("id")) == req.phrase_id)

            target_phrase["lyrics_source"] = "confirmed"

        if req.action in RESING:
            if reason := lyric_error(target_phrase):
                raise HTTPException(422, reason)
        target_phrase["user_action"] = req.action
        target_phrase["dirty"] = True

        artifacts = copy.deepcopy(cov.get("artifacts") or {})
        proj_dir = Path(proj["project_dir"])
        # A forced retry can share its cache key with a previously approved take.
        # Isolate each attempt so even a failed write can never replace that take.
        attempt = uuid.uuid4().hex
        cand_dir = proj_dir / "v3" / "candidates" / attempt
        cand_dir.mkdir(parents=True, exist_ok=True)
        model = repo.get_model(cov["model_id"]) if cov.get("model_id") else None
        preset = {**DEFAULT_V3_PRESET, **(cov.get("preset") or {})}

        if req.action == "rvc_retry":
            preset.update(retry_params(preset))

        diag_trace_on = is_diagnostics_trace_enabled(settings=repo.get_settings())
        try:
            res = orchestrator._dispatch_worker_stage(
                job_type="svs_render",
                payload={
                    "score": score,
                    "phrase_ids": [req.phrase_id],
                    "phrase_actions": {req.phrase_id: req.action},
                    "candidate_only": True,
                    "require_real_svs": True,
                    "require_rvc": True,
                    "cache_dir": str(cand_dir),
                    "output_vocal_path": str(artifacts.get("direct_vocal_a") or (proj_dir / "v3" / "direct_vocal_a.wav")),
                    "reference_vocal_path": str(artifacts.get("lead_dry") or cov["source_audio_path"]),
                    "model_id": str((model or {}).get("id") or ""),
                    "model_version": str((model or {}).get("updated_at") or ""),
                    "rvc_checkpoint_path": str((model or {}).get("checkpoint_path") or ""),
                    "rvc_index_path": str((model or {}).get("index_path") or ""),
                    "index_rate": float(preset.get("index_rate", 0.70)),
                    "protect": float(preset.get("protect", 0.33)),
                    "rms_mix_rate": float(preset.get("rms_mix_rate", 0.80)),
                    "models_cache_dir": str(dirs["models_cache"]),
                    "diagnostics_trace": diag_trace_on,
                    "trace_dir": str(proj_dir / "v3" / "trace"),
                },
                work_dir=proj_dir / "v3" / f"work_resing_{req.phrase_id}",
                progress_cb=lambda _s, _p, _m: None,
                cover_id=cover_id,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"单句重做失败（原直出 A 未受影响）: {exc}") from exc

        candidate = (res.get("candidate_manifest") or {}).get(req.phrase_id)
        skipped = (res.get("skipped_reasons") or {}).get(req.phrase_id)
        if skipped or not candidate or candidate.get("action") != req.action:
            raise HTTPException(422, skipped or "本次未生成指定候选，已保留直出 A。")
        _require_candidate(cov, candidate, target_phrase)
        manifest = dict(artifacts.get("candidate_manifest") or {})
        manifest[req.phrase_id] = {**candidate, "take_id": attempt}
        artifacts["candidate_manifest"] = manifest
        (artifacts.get("refine_skipped_reasons") or {}).pop(req.phrase_id, None)
        if res.get("phrase_traces") and req.phrase_id in res["phrase_traces"]:
            p_traces = dict(artifacts.get("phrase_traces") or {})
            tr = copy.deepcopy(res["phrase_traces"][req.phrase_id])
            tr["take_id"] = attempt
            p_start = float(target_phrase.get("start") or 0.0)
            p_end = float(target_phrase.get("end") or p_start)
            cps = tr.setdefault("checkpoints", {})
            if artifacts.get("lead_dry"):
                cps.setdefault(
                    "lead_dry",
                    build_audio_checkpoint("lead_dry", wav_path=artifacts["lead_dry"], start_sec=p_start, end_sec=p_end, backend="lead_dry"),
                )
            if artifacts.get("direct_vocal_a"):
                cps.setdefault(
                    "direct_a",
                    build_audio_checkpoint("direct_a", wav_path=artifacts["direct_vocal_a"], start_sec=p_start, end_sec=p_end, backend="direct_rvc_a"),
                )
            tr.update(localize_first_fault(tr))
            p_traces[req.phrase_id] = tr
            artifacts["phrase_traces"] = p_traces

        # Ensure diagnostics contains an entry for this phrase so Review UI shows it immediately
        diagnostics = copy.deepcopy(cov.get("diagnostics") or [])
        existing_diag = next((d for d in diagnostics if str(d.get("phrase_id")) == req.phrase_id), None)
        if existing_diag is None:
            diagnostics.append(
                {
                    "phrase_id": req.phrase_id,
                    "start": float(target_phrase.get("start") or 0.0),
                    "end": float(target_phrase.get("end") or 0.0),
                    "lyrics": str(target_phrase.get("new_lyrics") or target_phrase.get("orig_lyrics") or ""),
                    "issue_type": "manual_resing",
                    "reason": f"手动指定重做（{req.action}）",
                    "severity": "medium",
                    "suggested_action": req.action,
                    "flagged": True,
                    "candidate_ready": req.phrase_id in manifest,
                }
            )
        else:
            existing_diag["lyrics"] = target_phrase.get("new_lyrics") or target_phrase.get("orig_lyrics") or ""
            existing_diag["flagged"] = True
            existing_diag["suggested_action"] = req.action
            existing_diag["candidate_ready"] = req.phrase_id in manifest

        try:
            updated = repo.update_v3_cover(
                cover_id,
                expected_version=req.expected_version,
                bump_version=True,
                artifacts=artifacts,
                diagnostics=diagnostics,
                append_log={"level": "info", "message": f"单句 {req.phrase_id} 已生成新候选 B ({req.action})，直出 A 未覆盖"},
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        assert updated is not None
        repo.update_project(cov["project_id"], score=score)
        return {
            "ok": True,
            "candidate": manifest.get(req.phrase_id),
            "cover": _attach_cover_view_fields(repo, updated, include_score=True),
        }

    @router.post("/covers/{cover_id}/export")
    def api_v3_export_cover(cover_id: str, req: V3ExportRequest) -> dict[str, Any]:
        """Compose selected A/B decisions into a brand-new versioned WAV (never overwriting direct A) or rollback."""
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        artifacts = copy.deepcopy(cov.get("artifacts") or {})
        export_versions = list(artifacts.get("export_versions") or [])
        direct_a = str(artifacts.get("direct_vocal_a") or "")
        if direct_a and Path(direct_a).is_file() and not any(int(v.get("version", -1)) == 1 for v in export_versions):
            export_versions.insert(
                0,
                {
                    "version": 1,
                    "label": "直接换声 A（原始只读）",
                    "path": direct_a,
                    "replaced_phrases": [],
                    "created_at": cov.get("created_at") or utc_now(),
                },
            )

        if req.rollback_version is not None:
            target_v = next((v for v in export_versions if int(v.get("version", -1)) == int(req.rollback_version)), None)
            if target_v is None or not Path(str(target_v.get("path") or "")).is_file():
                raise HTTPException(status_code=404, detail=f"未找到可回退的导出版本 v{req.rollback_version}")
            artifacts["export_versions"] = export_versions
            artifacts["active_export_path"] = target_v["path"]
            updated = repo.update_v3_cover(
                cover_id,
                bump_version=True,
                artifacts=artifacts,
                append_log={"level": "info", "message": f"已回退当前导出版本至 v{req.rollback_version}"},
            )
            assert updated is not None
            return {"ok": True, "export": target_v, "cover": _attach_cover_view_fields(repo, updated)}

        if not direct_a or not Path(direct_a).is_file():
            raise HTTPException(status_code=400, detail="基础直出 A 尚未生成，无法导出")

        proj = repo.get_project(cov["project_id"])
        proj_dir = Path((proj or {}).get("project_dir") or (dirs["projects"] / cov["project_id"]))
        exports_dir = Path(req.output_dir).expanduser().resolve() if req.output_dir.strip() else (proj_dir / "v3" / "exports")
        exports_dir.mkdir(parents=True, exist_ok=True)

        next_ver = (max((int(v.get("version", 0)) for v in export_versions), default=1) + 1)
        out_path = exports_dir / f"{cov['id']}_v{next_ver}.wav"

        from app.services.v3_audio_splice import splice_candidates_onto_direct_a

        decisions_map = (cov.get("decisions") or {}).get("phrases") or {}
        cand_manifest = artifacts.get("candidate_manifest") or {}
        replacements: list[dict[str, Any]] = []
        score_by_id = {p["id"]: p for p in ((proj or {}).get("score") or {}).get("phrases", [])}
        for pid, dec in decisions_map.items():
            if dec.get("choice") == "B":
                c_wav = dec.get("candidate_wav") or (cand_manifest.get(pid) or {}).get("wav_path")
                c_meta = cand_manifest.get(pid) or {}
                _require_candidate(cov, {**c_meta, "wav_path": c_wav}, score_by_id.get(pid))
                if c_wav:
                    replacements.append(
                        {
                            "phrase_id": pid,
                            "start": float(c_meta.get("start", 0.0)),
                            "end": float(c_meta.get("end", 0.0)),
                            "wav_path": str(c_wav),
                            "action": dec.get("action") or c_meta.get("action") or "resing_f0",
                        }
                    )

        splice_info = splice_candidates_onto_direct_a(
            direct_vocal_a_path=Path(direct_a),
            replacements=replacements,
            output_path=out_path,
        )
        ver_entry = {
            "version": next_ver,
            "label": req.label.strip() or (f"精修导出 v{next_ver}（替换 {len(replacements)} 句）" if replacements else f"直出导出 v{next_ver}"),
            "path": str(out_path),
            "replaced_phrases": [r["phrase_id"] for r in replacements],
            "splice_trace": splice_info.get("trace") or [],
            "created_at": utc_now(),
        }
        export_versions.append(ver_entry)
        artifacts["export_versions"] = export_versions
        artifacts["active_export_path"] = str(out_path)
        if is_diagnostics_trace_enabled(settings=repo.get_settings()) or artifacts.get("phrase_traces"):
            p_traces = copy.deepcopy(artifacts.get("phrase_traces") or {})
            for rep in replacements:
                pid = str(rep["phrase_id"])
                tr = p_traces.setdefault(
                    pid,
                    {
                        "phrase_id": pid,
                        "action": str(rep.get("action") or ""),
                        "start": float(rep.get("start") or 0.0),
                        "end": float(rep.get("end") or 0.0),
                        "checkpoints": {},
                    },
                )
                tr.setdefault("checkpoints", {})["export_readback"] = build_audio_checkpoint(
                    "export_readback",
                    wav_path=out_path,
                    start_sec=float(rep.get("start") or 0.0),
                    end_sec=float(rep.get("end") or 0.0),
                    backend=f"export_v{next_ver}",
                )
                tr.update(localize_first_fault(tr))
            artifacts["phrase_traces"] = p_traces

        updated = repo.update_v3_cover(
            cover_id,
            bump_version=True,
            status="completed",
            artifacts=artifacts,
            append_log={"level": "info", "message": f"已导出新版本 v{next_ver}（替换 {len(replacements)} 句，原始 A 保持只读）"},
        )
        assert updated is not None
        return {"ok": True, "export": ver_entry, "cover": _attach_cover_view_fields(repo, updated)}

    @router.get("/covers/{cover_id}/download")
    def api_v3_download_export(cover_id: str, version: int | None = Query(None)) -> FileResponse:
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        artifacts = cov.get("artifacts") or {}
        target_p = ""
        if version is not None:
            match = next((v for v in (artifacts.get("export_versions") or []) if int(v.get("version", -1)) == version), None)
            if match:
                target_p = str(match.get("path") or "")
        else:
            target_p = str(artifacts.get("active_export_path") or artifacts.get("direct_vocal_a") or "")
        if not target_p or not Path(target_p).is_file():
            raise HTTPException(status_code=404, detail="导出音频尚未生成")
        safe_title = "".join(ch for ch in cov["title"] if ch not in '\\/:*?"<>|').strip() or cov["id"]
        return FileResponse(target_p, media_type="audio/wav", filename=f"{safe_title}_v3.wav")

    @router.get("/covers/{cover_id}/audio/{slot}")
    def api_v3_stream_audio(cover_id: str, slot: str, request: Request, phrase_id: str = Query("")) -> Response:
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        artifacts = cov.get("artifacts") or {}
        if slot == "source":
            p = cov.get("source_audio_path") or ""
        elif slot == "direct_a":
            p = artifacts.get("direct_vocal_a") or ""
        elif slot == "active_export":
            p = artifacts.get("active_export_path") or artifacts.get("direct_vocal_a") or ""
        elif slot == "instrumental":
            p = artifacts.get("instrumental") or cov.get("accompaniment_path") or ""
        elif slot == "backing_harmonies":
            p = artifacts.get("backing_harmonies") or ""
        elif slot == "candidate":
            cand = (artifacts.get("candidate_manifest") or {}).get(phrase_id) or {}
            project = repo.get_project(cov["project_id"]) or {}
            phrases = (project.get("score") or {}).get("phrases") or []
            _require_candidate(cov, cand, next((ph for ph in phrases if ph.get("id") == phrase_id), None))
            p = cand.get("wav_path") or ""
        else:
            raise HTTPException(status_code=400, detail=f"未知音频槽位: {slot}")
        if not p or not Path(p).is_file():
            raise HTTPException(status_code=404, detail=f"音频尚不可用 ({slot})")
        return build_range_response(Path(p).expanduser().resolve(), request.headers.get("range"))

    @router.get("/covers/{cover_id}/peaks")
    def api_v3_get_peaks(cover_id: str, slot: str = Query("direct_a"), bins: int = Query(240, ge=32, le=1000)) -> dict[str, Any]:
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        artifacts = cov.get("artifacts") or {}
        if slot == "direct_a":
            p = artifacts.get("direct_vocal_a") or cov.get("source_audio_path") or ""
        elif slot == "active_export":
            p = artifacts.get("active_export_path") or artifacts.get("direct_vocal_a") or cov.get("source_audio_path") or ""
        else:
            p = cov.get("source_audio_path") or ""
        if not p or not Path(p).is_file():
            return {"ok": True, "peaks": [], "duration_sec": 0.0, "sample_rate": 48000}
        return {"ok": True, **compute_audio_peaks(p, n_bins=bins)}

    @router.get("/models/{model_id}/preset")
    def api_v3_get_model_preset(model_id: str) -> dict[str, Any]:
        if repo.get_model(model_id) is None:
            raise HTTPException(status_code=404, detail="Model not found")
        saved = repo.get_v3_model_preset(model_id)
        return {"ok": True, "preset": {**DEFAULT_V3_PRESET, **saved}}

    @router.put("/models/{model_id}/preset")
    def api_v3_put_model_preset(model_id: str, req: V3ModelPresetRequest) -> dict[str, Any]:
        if repo.get_model(model_id) is None:
            raise HTTPException(status_code=404, detail="Model not found")
        merged = {**DEFAULT_V3_PRESET, **(req.preset or {})}
        saved = repo.save_v3_model_preset(model_id, merged)
        return {"ok": True, "preset": saved}

    installer = SeparationInstaller(dirs["models_cache"], lambda: is_offline_mode(repo.get_settings()))

    @router.get("/separation_models")
    def get_separation_install() -> dict[str, Any]:
        return installer.snapshot()

    def require_local_install(request: Request) -> None:
        # This local service also exposes legacy CORS routes. Reject cross-site downloads.
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            raise HTTPException(403, "请在本机工作台发起下载。")
        if request.headers.get("x-vca-install") != "1":
            raise HTTPException(400, "缺少安装确认。")

    @router.post("/separation_models/pause")
    def pause_separation_install(request: Request) -> dict[str, Any]:
        require_local_install(request)
        return installer.pause()

    @router.post("/separation_models", status_code=202)
    def install_separation_models(
        request: Request, model_id: str = "all",
        source: Literal["auto", "cn", "direct"] = "auto",
        threads: int = Query(4, ge=1, le=8),
    ) -> dict[str, Any]:
        require_local_install(request)
        if model_id != "all" and model_id not in MODELS:
            raise HTTPException(400, "不支持该模型。")
        if is_offline_mode(repo.get_settings()):
            raise HTTPException(409, "严格离线模式禁止下载。")
        status = inspect_offline_capabilities(models_cache_dir=dirs["models_cache"])
        ids = [r["id"] for r in status["resources"] if r["id"] in MODELS
               and not r["present"] and model_id in ("all", r["id"])]
        if not ids:
            return {"state": "done"}
        try:
            return installer.start(ids, source, threads)
        except (PermissionError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/offline_status")
    def api_v3_offline_status() -> dict[str, Any]:
        settings = repo.get_settings()
        return {
            "ok": True,
            **inspect_offline_capabilities(
                models_cache_dir=dirs["models_cache"],
                offline_mode=bool(settings.get("offline_mode", False)),
            ),
        }

    @router.put("/offline_mode")
    def api_v3_set_offline_mode(enabled: bool = Query(...)) -> dict[str, Any]:
        repo.set_setting("offline_mode", bool(enabled))
        return {
            "ok": True,
            **inspect_offline_capabilities(
                models_cache_dir=dirs["models_cache"],
                offline_mode=bool(enabled),
            ),
        }

    @router.get("/diagnostics_trace")
    def api_v3_get_diagnostics_trace() -> dict[str, Any]:
        return {"ok": True, "enabled": is_diagnostics_trace_enabled(settings=repo.get_settings())}

    @router.put("/diagnostics_trace")
    def api_v3_set_diagnostics_trace(enabled: bool = Query(...)) -> dict[str, Any]:
        repo.set_setting("diagnostics_trace", bool(enabled))
        return {"ok": True, "enabled": bool(enabled)}

    @router.post("/covers/{cover_id}/trace/playback")
    def api_v3_record_playback_trace(cover_id: str, req: V3PlaybackTraceRequest) -> dict[str, Any]:
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        artifacts = copy.deepcopy(cov.get("artifacts") or {})
        p_traces = dict(artifacts.get("phrase_traces") or {})
        proj = repo.get_project(cov["project_id"]) or {}
        phrases = (proj.get("score") or {}).get("phrases") or []
        ph = next((p for p in phrases if str(p.get("id")) == req.phrase_id), None)
        cand = (artifacts.get("candidate_manifest") or {}).get(req.phrase_id) or {}
        p_start = float((ph or cand).get("start") or 0.0)
        p_end = float((ph or cand).get("end") or p_start)

        tr = copy.deepcopy(
            p_traces.get(req.phrase_id)
            or {
                "phrase_id": req.phrase_id,
                "action": str(cand.get("action") or ""),
                "start": p_start,
                "end": p_end,
                "lyrics": {
                    "source": str((ph or {}).get("lyrics_source") or ""),
                    "text": str((ph or {}).get("new_lyrics") or (ph or {}).get("orig_lyrics") or ""),
                },
                "checkpoints": {},
            }
        )
        tr["client_playback"] = {
            "loaded_take_id": req.loaded_take_id,
            "http_status": req.http_status,
            "media_error": req.media_error,
            "fallback_to_a": bool(req.fallback_to_a),
            "fallback_reason": req.fallback_reason,
            "recorded_at": utc_now(),
        }
        tr.update(localize_first_fault(tr))
        p_traces[req.phrase_id] = tr
        artifacts["phrase_traces"] = p_traces
        updated = repo.update_v3_cover(cover_id, artifacts=artifacts)
        assert updated is not None
        return {"ok": True, "trace": tr}

    app.include_router(router)

    @app.websocket("/ws/v3/covers")
    async def ws_v3_covers(ws: WebSocket) -> None:
        await v3_hub.connect(ws)
        try:
            snapshot = [_attach_cover_view_fields(repo, c) for c in repo.list_v3_covers(limit=50)]
            await ws.send_json({"type": "v3_snapshot", "covers": snapshot})
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            v3_hub.disconnect(ws)

    return orchestrator
