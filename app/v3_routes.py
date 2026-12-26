"""VCA-Studio V3 REST & WebSocket API routes (M2-01, M3-03, M4-01).

Cleanly isolated from V2 endpoints so V2 Workbench & Training remain 100% intact.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import soundfile as sf
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from vca_candidate import FORBIDDEN_RVC_BACKENDS, RESING, evaluate_candidate, evaluate_lyrics, retry_params
from vca_trace import build_audio_checkpoint, file_sha256_digest, is_diagnostics_trace_enabled, localize_first_fault

from app.db.repo import SQLiteRepo, utc_now
from app.services.offline_manifest import inspect_offline_capabilities, is_offline_mode
from app.services.separation_install import MODELS, SeparationInstaller
from app.services.v3_attempt_history import group_attempt_history
from app.services.v3_cover_orchestrator import (
    DEFAULT_V3_PRESET,
    V3CoverOrchestrator,
    compute_audio_peaks,
    detect_audio_input_mode,
    make_initial_stages,
    resolve_local_dry_vocal,
)
from app.services.audio_metadata import read_lyric_search_tags
from app.services.v3_lyrics_workspace import original_a_score, reconcile_lyric_score, render_lrc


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
    take_id: str | None = None
    expected_version: int | None = None
    action: str | None = None


class V3UndoDecisionRequest(BaseModel):
    expected_version: int | None = None


class V3ForceResingPhraseRequest(BaseModel):
    phrase_id: str
    action: Literal["resing_f0", "resing_midi", "rvc_retry", "clean_local"] = "resing_f0"
    new_lyrics: str | None = None
    edit_start: float | None = None
    edit_end: float | None = None
    expected_version: int | None = None


class V3AlignLyricsRequest(BaseModel):
    lyrics_text: str = Field(default="", max_length=1048576)
    expected_version: int = Field(ge=0)


class V3LyricsPreflightRequest(BaseModel):
    phrase_id: str
    new_lyrics: str = ""
    edit_start: float | None = None
    edit_end: float | None = None


class V3ExportRequest(BaseModel):
    expected_version: int | None = None
    label: str = ""
    output_dir: str = ""
    rollback_version: int | None = None
    export_mode: Literal["vocal_pcm", "master_mix"] = "vocal_pcm"
    loudness_preset: Literal["streaming", "hot"] = "streaming"


class V3ModelPresetRequest(BaseModel):
    preset: dict[str, Any] = Field(default_factory=dict)


class V3PlaybackTraceRequest(BaseModel):
    phrase_id: str
    loaded_take_id: str = ""
    http_status: int | None = None
    media_error: str = ""
    fallback_to_a: bool = False
    fallback_reason: str = ""


class V3LibrarySaveRequest(BaseModel):
    title: str
    source_origin: str = "local_authorized"
    license_note: str = ""
    musical_key: str = ""
    source_audio_path: str = ""
    lead_dry_path: str = ""
    lead_raw_path: str = ""
    backing_harmonies_path: str = ""
    instrumental_path: str = ""
    score: dict[str, Any] = Field(default_factory=dict)
    note: str = "初始入库"


class V3LibraryFromCoverRequest(BaseModel):
    title: str = ""
    license_note: str = ""
    musical_key: str = ""
    note: str = "从精修任务保存至本地曲库"


class V3LibraryRelocateRequest(BaseModel):
    files: dict[str, str] = Field(default_factory=dict)
    allow_modified: bool = False
    note: str = "本地文件重定位"


class V3LibraryRollbackRequest(BaseModel):
    version: int


class V3LibraryCreateCoverRequest(BaseModel):
    model_id: str | None = None
    preset: dict[str, Any] = Field(default_factory=dict)
    auto_refine: bool = True
    version: int | None = None
    allow_changed_files: bool = False
    title: str = ""


def _is_wav_playable(wav_path: Path) -> bool:
    if not wav_path.is_file():
        return False
    try:
        info = sf.info(str(wav_path))
        return int(info.frames) > 0 and int(info.samplerate) > 0
    except Exception:
        return False


def _compute_monitor_gain_b(
    direct_a_path: Path | None,
    cand_path: Path,
    start_sec: float,
    end_sec: float,
) -> float:
    """Compute a read-only client monitoring volume gain for B relative to A.

    Strictly for preview loudness matching; NEVER modifies any audio file on disk.
    """
    if direct_a_path is None or not direct_a_path.is_file() or not cand_path.is_file():
        return 1.0
    try:
        a_info = sf.info(str(direct_a_path))
        sr = int(a_info.samplerate)
        if sr <= 0 or a_info.frames <= 0:
            return 1.0
        s0 = max(0, int(round(max(0.0, start_sec) * sr)))
        s1 = min(int(a_info.frames), int(round(max(start_sec + 0.05, end_sec) * sr)))
        if s1 <= s0:
            return 1.0
        a_wav, _ = sf.read(str(direct_a_path), start=s0, frames=s1 - s0, dtype="float32", always_2d=False)
        b_wav, _ = sf.read(str(cand_path), dtype="float32", always_2d=False)
        if getattr(a_wav, "ndim", 1) > 1:
            a_wav = np.mean(a_wav, axis=-1)
        if getattr(b_wav, "ndim", 1) > 1:
            b_wav = np.mean(b_wav, axis=-1)
        a_rms = float(np.sqrt(np.mean(np.square(a_wav.astype(np.float64))) + 1e-12))
        b_rms = float(np.sqrt(np.mean(np.square(b_wav.astype(np.float64))) + 1e-12))
        if a_rms < 1e-5 or b_rms < 1e-5:
            return 1.0
        return round(min(2.0, max(0.5, a_rms / b_rms)), 3)
    except Exception:
        return 1.0


def classify_cover_phrases(
    cover: dict[str, Any],
    score: dict[str, Any] | None = None,
    *,
    include_audio_metrics: bool = False,
) -> dict[str, Any]:
    """Classify phrases into Q09 review buckets: needs_lyrics / pending_listen / kept_a / adopted."""
    artifacts = cover.get("artifacts") or {}
    diags = cover.get("diagnostics") or []
    diags_by_id = {str(d.get("phrase_id")): d for d in diags if d.get("phrase_id")}
    decisions_map = (cover.get("decisions") or {}).get("phrases") or {}
    cand_manifest = artifacts.get("candidate_manifest") or {}
    preview_takes = artifacts.get("preview_takes") or {}
    skipped_reasons = artifacts.get("refine_skipped_reasons") or {}
    latest_reject: dict[str, str] = {}
    for pid, entries in group_attempt_history(artifacts.get("auto_attempt_history")).items():
        for entry in entries:
            if entry.get("status") == "accepted" or entry.get("accepted") is True:
                latest_reject.pop(pid, None)  # A successful retry supersedes the failure.
            elif isinstance(reason := entry.get("rejection_reason"), str) and reason.strip():
                latest_reject[pid] = reason.strip()

    score_phrases = (score or {}).get("phrases") or []
    ordered_ids: list[str] = []
    score_by_id: dict[str, dict[str, Any]] = {}
    for p in score_phrases:
        pid = str(p.get("id") or "")
        if pid:
            score_by_id[pid] = p
            if pid not in ordered_ids:
                ordered_ids.append(pid)
    for d in diags:
        pid = str(d.get("phrase_id") or "")
        if pid and pid not in ordered_ids:
            ordered_ids.append(pid)

    direct_a_raw = str(artifacts.get("direct_vocal_a") or "")
    direct_a_path = Path(direct_a_raw) if direct_a_raw and Path(direct_a_raw).is_file() else None

    buckets: dict[str, list[str]] = {
        "needs_lyrics": [],
        "pending_listen": [],
        "kept_a": [],
        "adopted": [],
    }
    meta: dict[str, dict[str, Any]] = {}

    for pid in ordered_ids:
        p_obj = score_by_id.get(pid) or {}
        d_obj = diags_by_id.get(pid) or {}
        dec = decisions_map.get(pid) or {}
        cand = cand_manifest.get(pid) or {}

        raw_lyrics = str(p_obj.get("new_lyrics") or p_obj.get("orig_lyrics") or d_obj.get("lyrics") or "").strip()
        lyrics_source = str(p_obj.get("lyrics_source") or "")
        lyrics_confirmed = p_obj.get("lyrics_confirmed")
        suggested_action = str(d_obj.get("suggested_action") or "keep_direct")
        flagged = bool(d_obj.get("flagged"))

        is_placeholder = bool(re.fullmatch(r"啦+", raw_lyrics)) and lyrics_source not in ("confirmed", "provided")
        unconfirmed_lyrics = (
            lyrics_source == "missing"
            or (not raw_lyrics and (flagged or lyrics_source != ""))
            or is_placeholder
            or (lyrics_confirmed is False and lyrics_source not in ("confirmed", "provided"))
        )

        cand_wav_raw = str(cand.get("wav_path") or "")
        cand_path = Path(cand_wav_raw) if cand_wav_raw else None
        cand_action = str(cand.get("action") or "")
        # A committed phrase may still lack lyrics while a preview carries its own confirmed score.
        candidate_confirmed = (cand.get("score_snapshot") or {}).get("lyrics_confirmed") is True
        blocked_resing = unconfirmed_lyrics and not candidate_confirmed and cand_action.startswith("resing_")
        cand_playable = bool(cand_path and not blocked_resing and _is_wav_playable(cand_path))

        skip_msg = str(skipped_reasons.get(pid) or "").strip()
        hist_msg = latest_reject.get(pid, "")
        if skip_msg and hist_msg and hist_msg not in skip_msg:
            rejection_reason = f"{skip_msg}（{hist_msg}）"
        else:
            rejection_reason = skip_msg or hist_msg

        choice = str(dec.get("choice") or "")
        if choice == "B":
            bucket = "adopted"
        elif choice == "A":
            bucket = "kept_a"
        elif not flagged and not cand_playable:
            bucket = "kept_a"
        elif (
            (unconfirmed_lyrics and not cand_playable)
            or (lyrics_source == "asr" and not lyrics_confirmed and suggested_action.startswith("resing_") and not cand_playable)
        ):
            bucket = "needs_lyrics"
        else:
            bucket = "pending_listen"

        buckets[bucket].append(pid)

        monitor_gain_b = 1.0
        if include_audio_metrics and cand_playable and cand_path is not None:
            p_start = float(p_obj.get("start") if p_obj.get("start") is not None else d_obj.get("start") or 0.0)
            p_end = float(p_obj.get("end") if p_obj.get("end") is not None else d_obj.get("end") or p_start)
            audition = cand.get("audition") or {}
            monitor_gain_b = _compute_monitor_gain_b(
                direct_a_path, Path(audition["wav_path"]) if audition else cand_path,
                float(audition.get("start", p_start)), float(audition.get("end", p_end)),
            )

        meta[pid] = {
            "bucket": bucket,
            "rejection_reason": rejection_reason,
            "candidate_playable": cand_playable,
            "monitor_gain_b": monitor_gain_b,
            "preview_take_id": str(preview_takes.get(pid) or cand.get("take_id") or "") or None,
            "adopted_take_id": str(dec.get("take_id") or "") or None if choice == "B" else None,
        }

    counts = {k: len(v) for k, v in buckets.items()}
    return {
        "review_buckets": buckets,
        "review_bucket_counts": counts,
        "phrase_review_meta": meta,
        "pending_review_count": counts["needs_lyrics"] + counts["pending_listen"],
    }


def _attach_cover_view_fields(repo: SQLiteRepo, cover: dict[str, Any], include_score: bool = False) -> dict[str, Any]:
    out = copy.deepcopy(cover)
    model = repo.get_model(cover["model_id"]) if cover.get("model_id") else None
    out["model_name"] = (model or {}).get("name") or ""
    out["model_sample_rate"] = int((model or {}).get("sample_rate") or 48000)

    artifacts = out.get("artifacts") or {}
    out["playable_a"] = bool(artifacts.get("direct_vocal_a") and Path(artifacts["direct_vocal_a"]).is_file())
    out["playable_export"] = bool(artifacts.get("active_export_path") and Path(artifacts["active_export_path"]).is_file())

    active_exp_path = str(artifacts.get("active_export_path") or "")
    active_exp_ver: int | None = None
    for ver in artifacts.get("export_versions") or []:
        if isinstance(ver, dict) and str(ver.get("path") or "") == active_exp_path and active_exp_path:
            try:
                active_exp_ver = int(ver.get("version"))
            except (TypeError, ValueError):
                pass
            break
    out["active_export_version"] = active_exp_ver

    proj = repo.get_project(cover["project_id"]) if cover.get("project_id") else None
    score_obj = (proj or {}).get("score") or {}

    diags = out.get("diagnostics") or []
    flagged = [d for d in diags if d.get("flagged")]
    out["flagged_count"] = len(flagged)

    review_view = classify_cover_phrases(out, score_obj, include_audio_metrics=include_score)
    out["review_buckets"] = review_view["review_buckets"]
    out["review_bucket_counts"] = review_view["review_bucket_counts"]
    out["phrase_review_meta"] = review_view["phrase_review_meta"]
    out["pending_review_count"] = review_view["pending_review_count"]

    if include_score:
        out["score"] = score_obj
        out["direct_score"] = original_a_score(cover, score_obj)
    return out


def _build_take_span(wav_path: Path, start_sec: float, end_sec: float) -> dict[str, Any]:
    try:
        info = sf.info(str(wav_path))
        sr = int(info.samplerate)
        s0 = max(0, int(round(max(0.0, start_sec) * sr)))
        return {"sr": sr, "start_sample": s0, "end_sample_exclusive": s0 + int(info.frames)}
    except Exception:
        return {"sr": None, "start_sample": None, "end_sample_exclusive": None}


def _build_take_record(
    *,
    cover_id: str,
    phrase_id: str,
    take_id: str,
    cand: dict[str, Any],
    phrase: dict[str, Any] | None,
    check_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    wav_p = Path(str(cand.get("wav_path") or ""))
    p_start = float((phrase or cand).get("start") or 0.0)
    p_end = float((phrase or cand).get("end") or p_start)
    p_snap = copy.deepcopy(phrase) if isinstance(phrase, dict) else {}
    return {
        **cand,
        "take_id": take_id,
        "cover_id": cover_id,
        "phrase_id": phrase_id,
        "start": p_start,
        "end": p_end,
        "content_digest": str(cand.get("content_digest") or "") or file_sha256_digest(wav_p, prefix_len=0),
        "span": cand.get("span") or _build_take_span(wav_p, p_start, p_end),
        "lyrics_snapshot": cand.get("lyrics_snapshot")
        or {
            "orig_lyrics": str(p_snap.get("orig_lyrics") or ""),
            "new_lyrics": str(p_snap.get("new_lyrics") or ""),
            "lyrics_source": str(p_snap.get("lyrics_source") or ""),
        },
        "score_snapshot": cand.get("score_snapshot") or p_snap,
        "check_result": check_result or cand.get("check_result") or {"ok": True, "code": "ok", "message": ""},
        "created_at": str(cand.get("created_at") or utc_now()),
    }


def _verify_take_integrity(take_rec: dict[str, Any], *, phrase: dict[str, Any] | None = None, is_legacy: bool = False) -> None:
    """Verify file existence, content digest integrity, and legacy span uniqueness (never falls back to another take)."""
    wav_raw = str(take_rec.get("wav_path") or "").strip()
    if not wav_raw:
        raise HTTPException(404, "指定候选音频路径缺失，已阻止回退至其他版本。")
    wav_path = Path(wav_raw)
    if not wav_path.is_file():
        raise HTTPException(404, "指定候选音频文件不存在，已阻止静默切换至最新候选。")

    expected_digest = str(take_rec.get("content_digest") or "").strip()
    if expected_digest:
        actual_digest = file_sha256_digest(wav_path, prefix_len=0)
        if not actual_digest or actual_digest != expected_digest:
            raise HTTPException(422, "指定候选音频内容摘要不匹配（文件可能已被篡改或损坏），请重新生成或改选 A。")

    if is_legacy and phrase and "start" in phrase and "end" in phrase:
        if "start" in take_rec and "end" in take_rec:
            p_start = float(phrase.get("start") or 0.0)
            p_end = float(phrase.get("end") or 0.0)
            c_start = float(take_rec.get("start") or 0.0)
            c_end = float(take_rec.get("end") or 0.0)
            if abs(c_start - p_start) > 0.15 or abs(c_end - p_end) > 0.15:
                raise HTTPException(422, "历史候选的时间区间与当前乐句不匹配，无法唯一映射，请改选 A 或重新生成。")


def _resolve_take_for_phrase(
    cov: dict[str, Any],
    proj: dict[str, Any] | None,
    phrase_id: str,
    requested_take_id: str | None = None,
    *,
    legacy_wav_hint: str = "",
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Resolve an exact take strictly scoped to `(cover_id, phrase_id)`.

    Never falls back to latest B when `requested_take_id` is missing, cross-cover, tampered, or deleted.
    """
    artifacts = cov.get("artifacts") or {}
    phrases = ((proj or {}).get("score") or {}).get("phrases") or []
    cur_phrase = next((p for p in phrases if str(p.get("id")) == phrase_id), None)

    takes_by_phrase = (artifacts.get("candidate_takes") or {}).get(phrase_id) or {}
    manifest_entry = (artifacts.get("candidate_manifest") or {}).get(phrase_id)

    if requested_take_id is not None:
        tid = str(requested_take_id).strip()
        if not tid:
            raise HTTPException(422, "缺少有效的候选 take_id，请刷新后重试。")
        # Reject path-like or cross-scope take IDs outright
        if "/" in tid or "\\" in tid or ".." in tid:
            raise HTTPException(404, "非法的候选 take_id。")
        rec = takes_by_phrase.get(tid)
        if rec is None and isinstance(manifest_entry, dict) and str(manifest_entry.get("take_id") or "") == tid:
            rec = manifest_entry
        if rec is None:
            raise HTTPException(404, f"未找到乐句 {phrase_id} 的候选版本 ({tid})，已拒绝回退至其他版本。")
        if rec.get("cover_id") and str(rec.get("cover_id")) != str(cov.get("id")):
            raise HTTPException(404, "越权的候选版本 ID，不属于当前任务。")
        if rec.get("phrase_id") and str(rec.get("phrase_id")) != phrase_id:
            raise HTTPException(404, "候选版本不属于指定乐句。")
        _verify_take_integrity(rec, phrase=rec.get("score_snapshot") or cur_phrase, is_legacy=False)
        snap = rec.get("score_snapshot") if isinstance(rec.get("score_snapshot"), dict) and rec["score_snapshot"] else cur_phrase
        return rec, snap

    # Legacy caller path (no take_id supplied):
    # 1. If a legacy decision bound a specific wav_path, match THAT exact path only (never latest B)
    if legacy_wav_hint:
        for t_rec in takes_by_phrase.values():
            if str(t_rec.get("wav_path") or "") == legacy_wav_hint:
                _verify_take_integrity(t_rec, phrase=t_rec.get("score_snapshot") or cur_phrase, is_legacy=False)
                snap = t_rec.get("score_snapshot") if isinstance(t_rec.get("score_snapshot"), dict) and t_rec["score_snapshot"] else cur_phrase
                return t_rec, snap
        if isinstance(manifest_entry, dict) and str(manifest_entry.get("wav_path") or "") == legacy_wav_hint:
            _verify_take_integrity(manifest_entry, phrase=cur_phrase, is_legacy=True)
            return manifest_entry, cur_phrase
        # Legacy decision pointing at an older file not matching latest manifest -> construct read-only record for that exact path
        legacy_rec = {
            "phrase_id": phrase_id,
            "wav_path": legacy_wav_hint,
            "start": float((cur_phrase or {}).get("start") or 0.0),
            "end": float((cur_phrase or {}).get("end") or 0.0),
        }
        _verify_take_integrity(legacy_rec, phrase=cur_phrase, is_legacy=True)
        return legacy_rec, cur_phrase

    if not isinstance(manifest_entry, dict) or not manifest_entry.get("wav_path"):
        raise HTTPException(422, "本次未生成可用的候选 B，请保留直出 A。")

    m_tid = str(manifest_entry.get("take_id") or "").strip()
    if m_tid and m_tid in takes_by_phrase:
        rec = takes_by_phrase[m_tid]
        _verify_take_integrity(rec, phrase=rec.get("score_snapshot") or cur_phrase, is_legacy=False)
        snap = rec.get("score_snapshot") if isinstance(rec.get("score_snapshot"), dict) and rec["score_snapshot"] else cur_phrase
        return rec, snap

    _verify_take_integrity(manifest_entry, phrase=cur_phrase, is_legacy=True)
    return manifest_entry, cur_phrase


def _require_candidate(
    cover: dict,
    cand: dict,
    phrase: dict | None = None,
    *,
    is_lyric_edit: bool = False,
) -> dict[str, Any]:
    """Never promote a missing, bypassed, silent or truncated take, including legacy candidates."""
    if not cand.get("wav_path"):
        msg = "改词未完成：本次未生成可用的候选 B，请保留直出 A。" if is_lyric_edit else "本次未生成可用的候选 B，请保留直出 A。"
        raise HTTPException(422, msg)
    rvc_backend = str(cand.get("rvc_backend") or "").strip().lower()
    if rvc_backend in FORBIDDEN_RVC_BACKENDS:
        msg = "候选未经过真实 RVC 音色转换（已阻止混入原唱/导唱音色），请保留直出 A 或检查模型权重后重试。"
        if is_lyric_edit:
            msg = f"改词未完成：{msg}"
        raise HTTPException(422, msg)
    timing = (
        cand
        if cand.get("bounded_edit") and "start" in cand and "end" in cand
        else (phrase if phrase and "start" in phrase and "end" in phrase else cand)
    )
    start = float(timing.get("start") or 0)
    duration = float(timing.get("end") or 0) - start
    check_res = evaluate_candidate(
        Path(cand["wav_path"]),
        duration,
        direct_a=(cover.get("artifacts") or {}).get("direct_vocal_a") or "",
        start=start,
        phrase=phrase,
        action=str(cand.get("action") or ""),
        is_lyric_edit=is_lyric_edit,
    )
    if not check_res["ok"]:
        msg = str(check_res["message"])
        if check_res["code"] in ("lyrics_unconfirmed", "lyric_reflow_incomplete"):
            raise HTTPException(422, msg)
        raise HTTPException(422, f"{msg}，请保留直出 A 或重新生成。")
    return check_res


def _take_layers(cov: dict, proj: dict | None, pid: str, take: dict, phrase: dict | None) -> list[dict]:
    """Resolve the immutable accepted parent chain, oldest first, never the latest preview."""
    layers: list[dict] = []
    visited: set[str] = set()
    while True:
        identity = str(take.get("take_id") or take.get("wav_path") or "")
        if identity in visited:
            raise HTTPException(422, "候选包含循环引用，无法试听或导出。")
        visited.add(identity)
        # A complete replacement of an older interval supersedes it, including its
        # fades. Partial overlaps remain ordered overlays: outside the new interval
        # the previously accepted PCM is untouched.
        start, end = float(take.get("start", 0)), float(take.get("end", 0))
        if not any(float(r.get("start", 0)) <= start and end <= float(r.get("end", 0)) for r in layers):
            _require_candidate(cov, take, phrase)
            layers.append(take)
        base = take.get("accepted_parent")
        if not base:
            return list(reversed(layers))
        if not isinstance(base, dict) or (not base.get("take_id") and not base.get("candidate_wav")):
            raise HTTPException(422, "候选缺少已采用的原始版本引用。")
        take, phrase = _resolve_take_for_phrase(
            cov, proj, pid, base.get("take_id"), legacy_wav_hint=base.get("candidate_wav") or "",
        )
        if base.get("content_digest") and file_sha256_digest(take["wav_path"], prefix_len=0) != base["content_digest"]:
            raise HTTPException(422, "原已采用候选文件摘要不匹配。")


def _accepted_phrase(cov: dict, pid: str, current: dict) -> dict:
    """Pending takes are not inputs to another edit unless the user adopts them."""
    artifacts = cov.get("artifacts") or {}
    direct = (artifacts.get("direct_phrase_scores") or {}).get(pid) or current
    decision = ((cov.get("decisions") or {}).get("phrases") or {}).get(pid) or {}
    if decision.get("choice") != "B":
        return copy.deepcopy(direct)
    tid = decision.get("take_id")
    rec = ((artifacts.get("candidate_takes") or {}).get(pid) or {}).get(tid) or {}
    snap = copy.deepcopy(rec.get("score_snapshot") or current)
    # Older bounded takes stored the whole phrase's notes but the clip's times.
    if rec.get("bounded_edit"):
        snap.update(start=current["start"], end=current["end"])
    return snap


# Both manual actions slice the original lead, not the accepted candidate's guide.
_ORIGINAL_SOURCE_ACTIONS = {"rvc_retry": "仅重跑 RVC", "clean_local": "句缘温和降噪清理"}


def _blocked_original_source_repair(message: str) -> HTTPException:
    return HTTPException(422, {"code": "accepted_pre_rvc_guide_unavailable", "message": message})


def _has_changed_words(snapshot: dict, direct_words: list[str]) -> bool:
    from app.services.score_reflow import extract_singable_chars

    original = extract_singable_chars(snapshot.get("orig_lyrics") or "")
    new = extract_singable_chars(snapshot.get("new_lyrics") or "")
    return bool(snapshot.get("lyric_modified") or snapshot.get("last_bounded_edit")
                or (new and new != original)
                or (direct_words and (new or original) and (new or original) != direct_words))


def _require_original_retry_source(cov: dict, proj: dict, pid: str, accepted: dict, *, action: str) -> None:
    """Verify use of the original lead for manual actions, never a take-local edited guide."""
    action_label = _ORIGINAL_SOURCE_ACTIONS[action]

    def unavailable() -> HTTPException:
        return _blocked_original_source_repair(
            f"{action_label}：无法验证与已采用歌词对应的整句 RVC 前导唱，已阻止使用原始干声。"
            "已采用的歌词和音频保持不变；如需新候选，请用当前歌词选择 F0 或 MIDI 重唱。"
        )

    _require_accepted_original_words(cov, proj, pid, accepted, unavailable)


def _require_accepted_original_words(
    cov: dict, proj: dict, pid: str, accepted: dict, unavailable: Callable[[], HTTPException],
) -> None:
    decision = ((cov.get("decisions") or {}).get("phrases") or {}).get(pid) or {}
    if decision.get("choice") != "B":
        return

    # Never inspect a mutable latest preview as though it were the accepted B.
    tid, hint = decision.get("take_id"), decision.get("candidate_wav")
    if not tid and not hint:
        raise unavailable()
    take, _ = _resolve_take_for_phrase(cov, proj, pid, tid, legacy_wav_hint=hint or "")
    if (take.get("bounded_edit") or take.get("accepted_parent")
            or not (take.get("score_snapshot") or take.get("lyrics_snapshot"))):
        # A legacy WAV pointer alone cannot attest which words were sung.
        raise unavailable()

    from app.services.score_reflow import extract_singable_chars

    direct = ((cov.get("artifacts") or {}).get("direct_phrase_scores") or {}).get(pid) or {}
    direct_words = extract_singable_chars(direct.get("new_lyrics") or direct.get("orig_lyrics") or "")
    # Edited score fields on old records vary. Cross-check the immutable take's
    # words with both its original transcription and the saved A score. A
    # diagnostic PCM16 excerpt or the converted B is not a reusable guide.
    for snap in (accepted, take.get("score_snapshot") or {}, take.get("lyrics_snapshot") or {}):
        if _has_changed_words(snap, direct_words):
            raise unavailable()


_LIBRARY_GUIDE_ERROR = (
    "无法验证曲库干声与已采用歌词一致，已阻止使用原始干声换声。原任务、试听和导出不受影响。"
    "如需复用改词，请使用与新歌词一致的完整 RVC 前导唱另行入库；不要使用已换声的 B 或导出成品。"
)


def _library_binding(digest: str, score: dict, confirmed: list, cover_id: str) -> dict:
    # Pinned to this version's portable content, not its location or a mutable source task.
    snapshot = json.dumps([score, confirmed], ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")).encode("utf-8")
    return {"schema": 1, "source_cover_id": cover_id, "lead_sha256": digest,
            "score_sha256": hashlib.sha256(snapshot).hexdigest()}


def _library_score_from_cover(cov: dict, proj: dict, lead_digest: str) -> dict:
    """Snapshot committed words only. A latest preview and a post-RVC B are never guides."""
    if not lead_digest:
        raise HTTPException(422, _LIBRARY_GUIDE_ERROR)
    arts = cov.get("artifacts") or {}
    if arts.get("library_reused_stems") and arts.get("library_input_sha256") != lead_digest:
        # Do not launder an unverified historical cross-task run by saving it again.
        raise HTTPException(422, _LIBRARY_GUIDE_ERROR)
    score = copy.deepcopy(proj.get("score") or {})
    decisions = (cov.get("decisions") or {}).get("phrases") or {}
    seen = set()
    for i, current in enumerate(score.get("phrases") or []):
        pid = str(current.get("id") or "")
        if not pid or pid in seen:
            raise HTTPException(422, _LIBRARY_GUIDE_ERROR)
        seen.add(pid)
        accepted = _accepted_phrase(cov, pid, current)
        if _has_changed_words(accepted, []):
            raise HTTPException(422, _LIBRARY_GUIDE_ERROR)
        if (decisions.get(pid) or {}).get("choice") == "B":
            try:
                _require_accepted_original_words(
                    cov, proj, pid, accepted, lambda: HTTPException(422, _LIBRARY_GUIDE_ERROR),
                )
            except HTTPException as exc:
                raise HTTPException(422, _LIBRARY_GUIDE_ERROR) from exc
        score["phrases"][i] = accepted
    if any(d.get("choice") == "B" and pid not in seen for pid, d in decisions.items()):
        raise HTTPException(422, _LIBRARY_GUIDE_ERROR)
    return score


def _restore_preview(artifacts: dict, pid: str, rec: dict) -> None:
    if rec.get("take_id"):
        artifacts.setdefault("preview_takes", {})[pid] = rec["take_id"]
        artifacts.setdefault("candidate_manifest", {})[pid] = rec


def _sync_diagnostic_lyrics(cov: dict, pid: str, score: dict | None) -> list:
    diagnostics = copy.deepcopy(cov.get("diagnostics") or [])
    phrase = next((p for p in (score or {}).get("phrases", []) if str(p.get("id")) == pid), None)
    if phrase:
        for diag in diagnostics:
            if str(diag.get("phrase_id")) == pid:
                diag["lyrics"] = phrase.get("new_lyrics") or phrase.get("orig_lyrics") or ""
    return diagnostics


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
            "metadata": read_lyric_search_tags(target) if role == "source" else {},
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
            stages=make_initial_stages(bool(req.auto_refine), align_lyrics=bool(req.lyrics_text.strip())),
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

        proj = repo.get_project(cov["project_id"])
        decisions = copy.deepcopy(cov.get("decisions") or {})
        phrases_map = dict(decisions.get("phrases") or {})
        undo_stack = list(decisions.get("undo_stack") or [])

        prev_entry = copy.deepcopy(phrases_map.get(req.phrase_id))
        previous_phrase = None
        artifacts = copy.deepcopy(cov.get("artifacts") or {})
        prev_user_action: str | None = None
        if proj and isinstance(proj.get("score"), dict):
            for p in proj["score"].get("phrases") or []:
                if str(p.get("id")) == req.phrase_id:
                    previous_phrase = _accepted_phrase(cov, req.phrase_id, p)
                    artifacts.setdefault("direct_phrase_scores", {}).setdefault(req.phrase_id, copy.deepcopy(p))
                    if prev_entry is not None:
                        previous_phrase["user_action"] = (
                            "keep_direct" if prev_entry.get("choice") == "A" else prev_entry.get("action")
                        )
                    prev_user_action = previous_phrase.get("user_action")
                    break

        resolved_take: dict[str, Any] = {}
        resolved_take_id: str | None = None
        if choice == "B":
            resolved_take, take_phrase = _resolve_take_for_phrase(cov, proj, req.phrase_id, req.take_id)
            _take_layers(cov, proj, req.phrase_id, resolved_take, take_phrase)
            _restore_preview(artifacts, req.phrase_id, resolved_take)
            resolved_take_id = str(resolved_take.get("take_id") or "").strip() or None

        undo_stack.append(
            {
                "phrase_id": req.phrase_id,
                "previous": prev_entry,
                "previous_user_action": prev_user_action,
                "previous_phrase": previous_phrase,
                "ts": utc_now(),
            }
        )
        if len(undo_stack) > 100:
            undo_stack = undo_stack[-100:]

        resolved_action = (
            req.action
            or (resolved_take.get("action") if choice == "B" else None)
            or ("keep_direct" if choice == "A" else "resing_f0")
        )
        phrases_map[req.phrase_id] = {
            "choice": choice,
            "take_id": resolved_take_id if choice == "B" else None,
            "action": resolved_action,
            "candidate_wav": str(resolved_take.get("wav_path") or "") if choice == "B" else "",
            "content_digest": str(resolved_take.get("content_digest") or "") if choice == "B" else "",
            "start": float(resolved_take.get("start") or 0.0) if choice == "B" else None,
            "end": float(resolved_take.get("end") or 0.0) if choice == "B" else None,
            "updated_at": utc_now(),
        }
        decisions["phrases"] = phrases_map
        decisions["undo_stack"] = undo_stack

        # Prepare updated project score WITHOUT writing yet — commit atomically in ONE SQLite transaction!
        updated_score: dict[str, Any] | None = None
        if proj and isinstance(proj.get("score"), dict):
            sc = copy.deepcopy(proj["score"])
            for p in sc.get("phrases") or []:
                if str(p.get("id")) == req.phrase_id:
                    snap = (
                        artifacts["direct_phrase_scores"].get(req.phrase_id)
                        if choice == "A" else resolved_take.get("score_snapshot")
                    )
                    if snap:
                        bounds = {k: p[k] for k in ("start", "end") if k in p}
                        p.clear()
                        p.update(copy.deepcopy(snap))
                        if resolved_take.get("bounded_edit"):
                            p.update(bounds)
                    p["user_action"] = "keep_direct" if choice == "A" else phrases_map[req.phrase_id]["action"]
            updated_score = sc

        try:
            updated = repo.update_v3_cover(
                cover_id,
                expected_version=req.expected_version if req.expected_version is not None else cov["version"],
                bump_version=True,
                decisions=decisions,
                artifacts=artifacts,
                diagnostics=_sync_diagnostic_lyrics(cov, req.phrase_id, updated_score),
                project_score=updated_score,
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
        prev_entry = last.get("previous")
        if prev_entry is None:
            phrases_map.pop(pid, None)
        else:
            phrases_map[pid] = copy.deepcopy(prev_entry)
        decisions["phrases"] = phrases_map
        decisions["undo_stack"] = undo_stack

        artifacts = copy.deepcopy(cov.get("artifacts") or {})
        prev_take = ((artifacts.get("candidate_takes") or {}).get(pid) or {}).get((prev_entry or {}).get("take_id"))
        if prev_take:
            _restore_preview(artifacts, pid, prev_take)
        # Restore the previous committed score, audio selection and diagnostics atomically.
        proj = repo.get_project(cov["project_id"])
        updated_score: dict[str, Any] | None = None
        if proj and isinstance(proj.get("score"), dict):
            sc = copy.deepcopy(proj["score"])
            for p in sc.get("phrases") or []:
                if str(p.get("id")) == pid:
                    if last.get("previous_phrase"):
                        p.clear()
                        p.update(copy.deepcopy(last["previous_phrase"]))
                    if "previous_user_action" in last:
                        if last["previous_user_action"] is None:
                            p.pop("user_action", None)
                        else:
                            p["user_action"] = last["previous_user_action"]
                    elif isinstance(prev_entry, dict):
                        p["user_action"] = "keep_direct" if prev_entry.get("choice") == "A" else prev_entry.get("action")
                    else:
                        p.pop("user_action", None)
            updated_score = sc

        try:
            updated = repo.update_v3_cover(
                cover_id,
                expected_version=req.expected_version if req.expected_version is not None else cov["version"],
                bump_version=True,
                decisions=decisions,
                artifacts=artifacts,
                diagnostics=_sync_diagnostic_lyrics(cov, pid, updated_score),
                project_score=updated_score,
                append_log={"level": "info", "message": f"撤销乐句 {pid} 的上次选择"},
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        assert updated is not None
        v3_hub.publish_threadsafe({"type": "v3_cover_update", "cover": _attach_cover_view_fields(repo, updated)})
        return {"ok": True, "undone": True, "cover": _attach_cover_view_fields(repo, updated, include_score=True)}

    def _require_bounded_edit_enabled() -> None:
        settings = repo.get_settings()
        if settings.get("v3_bounded_edit_enabled", True) is False:
            raise HTTPException(status_code=503, detail="限定区间改词已通过独立开关关闭，可在设置中重新启用。")

    @router.get("/bounded_edit/enabled")
    def api_v3_get_bounded_edit_enabled() -> dict[str, Any]:
        return {"ok": True, "bounded_edit_enabled": bool(repo.get_settings().get("v3_bounded_edit_enabled", True))}

    @router.put("/bounded_edit/enabled")
    def api_v3_set_bounded_edit_enabled(enabled: bool = Query(...)) -> dict[str, Any]:
        repo.set_setting("v3_bounded_edit_enabled", bool(enabled))
        return {"ok": True, "bounded_edit_enabled": bool(enabled)}

    @router.post("/covers/{cover_id}/lyrics_align")
    def api_v3_align_lyrics(cover_id: str, req: V3AlignLyricsRequest) -> dict[str, Any]:
        """Fill missing lyric metadata from this cover's local dry vocal; no audio render."""
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(404, "Cover task not found")
        if cov["version"] != req.expected_version or cov["status"] not in (
            "completed", "completed_direct_only", "needs_review"
        ):
            raise HTTPException(409, "任务状态或版本已变化；请完成当前处理后刷新")
        proj = repo.get_project(cov["project_id"])
        artifacts = copy.deepcopy(cov.get("artifacts") or {})
        direct = Path(str(artifacts.get("direct_vocal_a") or ""))
        lead = resolve_local_dry_vocal(cov, artifacts, proj)
        if proj is None or not direct.is_file() or not lead:
            raise HTTPException(422, "缺少本地直出 A 或主唱干声，无法安全对齐歌词")
        if len(req.lyrics_text.encode("utf-8")) > 1048576:
            raise HTTPException(422, "歌词超过 1 MiB")
        if not (proj.get("score") or {}).get("phrases") and (
            (cov.get("decisions") or {}).get("phrases") or any(
                artifacts.get(k) for k in ("direct_phrase_scores", "candidate_manifest", "candidate_takes", "preview_takes")
            )
        ):
            raise HTTPException(422, "历史候选缺少对应乐谱，不能安全替换时间轴")
        # Unique worker directory, no shared score.json / candidate overwrite.
        work_dir = Path(proj["project_dir"]) / "v3" / "lyric_alignment" / uuid.uuid4().hex
        try:
            duration = float(sf.info(lead).duration)
            src_digest = file_sha256_digest(lead, prefix_len=0)
            if not src_digest or duration <= 0:
                raise ValueError("无效的本地干声")
            result = orchestrator._dispatch_worker_stage(
                job_type="transcribe_score",
                payload={
                    "vocal_path": lead,
                    "lyrics_text": req.lyrics_text,
                    "output_score_path": str(work_dir / "worker_score.json"),
                    "models_cache_dir": str(dirs["models_cache"]),
                    "offline_mode": is_offline_mode(repo.get_settings()),
                    "_local_lyrics_only": True,
                },
                work_dir=work_dir,
                progress_cb=lambda _s, _p, _m: None,
                cover_id=cover_id,
            )
            if file_sha256_digest(lead, prefix_len=0) != src_digest:
                raise ValueError("对齐期间干声发生变化，请刷新后重试")
            score, filled, preserved = reconcile_lyric_score(
                cov, proj.get("score") or {}, result.get("score") or {}, duration,
            )
            score["transpose_vocal_semitones"] = int((cov.get("preset") or {}).get("transpose_semitones", 0))
            work_dir.mkdir(parents=True, exist_ok=True)
            score_path = work_dir / "merged_score.json"
            score_path.write_text(json.dumps(score, ensure_ascii=False, indent=2), encoding="utf-8")
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            raise HTTPException(422, f"歌词对齐未完成（原音频未修改）：{exc}") from exc
        artifacts["score_path"] = str(score_path)
        artifacts["lyric_score_source_sha256"] = src_digest
        diagnostics = copy.deepcopy(cov.get("diagnostics") or [])
        words_by_id = {str(p["id"]): str(p.get("new_lyrics") or p.get("orig_lyrics") or "")
                       for p in score.get("phrases") or []}
        for d in diagnostics:
            if str(d.get("phrase_id")) in words_by_id:
                d["lyrics"] = words_by_id[str(d["phrase_id"])]
        try:
            updated = repo.update_v3_cover(
                cover_id, expected_version=req.expected_version,
                expected_updated_at=cov["updated_at"], expected_status=cov["status"],
                expected_project_score=proj.get("score") or {}, bump_version=True,
                reject_if_cancelled=True, project_score=score, artifacts=artifacts,
                diagnostics=diagnostics, lyrics_text=req.lyrics_text or cov.get("lyrics_text") or "",
                append_log={"level": "info", "message": f"本地歌词对齐：补齐 {filled} 句，保护 {preserved} 句"},
            )
        except ValueError as exc:
            raise HTTPException(409, "任务已被修改；请刷新后重试") from exc
        if updated is None:
            raise HTTPException(409, "任务已取消")
        orchestrator._emit(updated)
        return {"ok": True, "cover": _attach_cover_view_fields(repo, updated, include_score=True),
                "filled_phrases": filled, "preserved_phrases": preserved}

    @router.get("/covers/{cover_id}/lyrics_lrc")
    def api_v3_lyrics_lrc(cover_id: str) -> Response:
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(404, "Cover task not found")
        proj = repo.get_project(cov["project_id"]) or {}
        phrases = []
        current_score = proj.get("score") or {}
        direct_by_id = {str(p["id"]): p for p in original_a_score(cov, current_score).get("phrases") or []}
        for p in current_score.get("phrases") or []:
            pid = str(p["id"])
            decision = ((cov.get("decisions") or {}).get("phrases") or {}).get(pid) or {}
            if decision.get("choice") == "B":
                take = (((cov.get("artifacts") or {}).get("candidate_takes") or {}).get(pid) or {}).get(decision.get("take_id")) or {}
                if not isinstance(take.get("score_snapshot"), dict) or not take["score_snapshot"]:
                    # A legacy adopted audio pointer has no trusted lyrics snapshot.
                    continue
                phrases.append(_accepted_phrase(cov, pid, p))
            elif pid in direct_by_id:
                phrases.append(direct_by_id[pid])
        try:
            lrc = render_lrc(phrases)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, "当前歌词时间轴无效") from exc
        if not lrc:
            raise HTTPException(422, "没有已确认的歌词可导出")
        return Response(lrc, media_type="text/plain; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="committed-lyrics.lrc"'})

    @router.post("/covers/{cover_id}/lyrics_preflight")
    def api_v3_lyrics_preflight(cover_id: str, req: V3LyricsPreflightRequest) -> dict[str, Any]:
        """Pre-check phrase capacity, adjustable time range, and character validity before lyric editing."""
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        proj = repo.get_project(cov["project_id"])
        phrases = (proj or {}).get("score", {}).get("phrases") or []
        if not phrases:
            raise HTTPException(status_code=400, detail="当前任务尚未生成乐句信息")
        idx = next((i for i, p in enumerate(phrases) if str(p.get("id")) == req.phrase_id), None)
        if idx is None:
            raise HTTPException(status_code=404, detail=f"未找到乐句: {req.phrase_id}")
        next_start = (
            float(phrases[idx + 1]["start"])
            if (idx + 1 < len(phrases) and phrases[idx + 1].get("start") is not None)
            else None
        )
        if req.edit_start is not None or req.edit_end is not None:
            _require_bounded_edit_enabled()
            from app.services.score_reflow import plan_bounded_lyric_edit

            return plan_bounded_lyric_edit(
                _accepted_phrase(cov, req.phrase_id, phrases[idx]),
                req.new_lyrics,
                edit_start=req.edit_start,
                edit_end=req.edit_end,
                next_phrase_start=next_start,
            )
        from app.services.score_reflow import preflight_lyric_reflow

        return preflight_lyric_reflow(phrases[idx], req.new_lyrics, next_phrase_start=next_start)

    @router.post("/covers/{cover_id}/resing_phrase")
    def api_v3_force_resing_phrase(cover_id: str, req: V3ForceResingPhraseRequest) -> dict[str, Any]:
        """Force-generate candidate B for ANY phrase (or Q11 bounded selection) without touching A."""
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        proj = repo.get_project(cov["project_id"])
        if proj is None or not (proj.get("score") or {}).get("phrases"):
            raise HTTPException(status_code=400, detail="当前任务尚未生成乐句信息，无法单句重唱")

        score = copy.deepcopy(proj["score"])
        phrases_list = score["phrases"]
        target_idx = next((i for i, p in enumerate(phrases_list) if str(p.get("id")) == req.phrase_id), None)
        if target_idx is None:
            raise HTTPException(status_code=404, detail=f"未找到乐句: {req.phrase_id}")
        artifacts = copy.deepcopy(cov.get("artifacts") or {})
        baseline = _accepted_phrase(cov, req.phrase_id, phrases_list[target_idx])
        artifacts.setdefault("direct_phrase_scores", {}).setdefault(req.phrase_id, copy.deepcopy(phrases_list[target_idx]))
        # A whole-phrase retry may reuse the displayed draft confirmation (legacy
        # workflow); a bounded edit must always build on the actual accepted score.
        editing_source = (
            baseline if req.action in _ORIGINAL_SOURCE_ACTIONS or req.edit_start is not None or req.edit_end is not None
            else phrases_list[target_idx]
        )
        target_phrase = phrases_list[target_idx] = copy.deepcopy(editing_source)
        next_phrase_start = (
            float(phrases_list[target_idx + 1]["start"])
            if (target_idx + 1 < len(phrases_list) and phrases_list[target_idx + 1].get("start") is not None)
            else None
        )

        if req.expected_version is not None and req.expected_version != cov["version"]:
            raise HTTPException(409, "任务已更新，请刷新后重试。")
        if req.action in _ORIGINAL_SOURCE_ACTIONS:
            if req.new_lyrics is not None or req.edit_start is not None or req.edit_end is not None:
                raise _blocked_original_source_repair(
                    f"{_ORIGINAL_SOURCE_ACTIONS[req.action]}不会生成改词导唱，也不支持局部选区。"
                    "请清除改词和选区后重试，或选择 F0 / MIDI 重唱；当前歌词和音频未修改。"
                )
            _require_original_retry_source(cov, proj, req.phrase_id, baseline, action=req.action)
        is_bounded_edit = req.edit_start is not None or req.edit_end is not None
        bounded_plan: dict[str, Any] | None = None
        is_lyric_edit = req.new_lyrics is not None
        if is_bounded_edit:
            _require_bounded_edit_enabled()
        if is_lyric_edit:
            if req.action not in RESING or not (req.new_lyrics or "").strip():
                raise HTTPException(422, "改词未完成：改词时请选择 SoulX 并填写完整歌词。")
            if is_bounded_edit:
                from app.services.score_reflow import plan_bounded_lyric_edit, reflow_score_bounded_phrase

                bounded_plan = plan_bounded_lyric_edit(
                    target_phrase,
                    (req.new_lyrics or "").strip(),
                    edit_start=req.edit_start,
                    edit_end=req.edit_end,
                    next_phrase_start=next_phrase_start,
                )
                if not bounded_plan["ok"]:
                    warn = bounded_plan.get("warning") or "限定改词区间无法容纳该歌词，请调整字数或选区。"
                    raise HTTPException(422, f"改词未完成：{warn}")
                try:
                    score, _ = reflow_score_bounded_phrase(
                        score,
                        req.phrase_id,
                        (req.new_lyrics or "").strip(),
                        edit_start=req.edit_start,
                        edit_end=req.edit_end,
                    )
                except ValueError as exc:
                    raise HTTPException(422, f"改词未完成：{exc}") from exc
                target_phrase = next(p for p in score["phrases"] if str(p.get("id")) == req.phrase_id)
            else:
                from app.services.score_reflow import preflight_lyric_reflow, reflow_score_phrase

                pf = preflight_lyric_reflow(
                    target_phrase,
                    (req.new_lyrics or "").strip(),
                    next_phrase_start=next_phrase_start,
                )
                if not pf["ok"]:
                    warn = pf.get("warning") or "新歌词超出当前句可容纳范围，请精简字数或调整范围。"
                    raise HTTPException(422, f"改词未完成：{warn}")

                score, _ = reflow_score_phrase(score, req.phrase_id, (req.new_lyrics or "").strip())
                target_phrase = next(p for p in score["phrases"] if str(p.get("id")) == req.phrase_id)

            target_phrase["lyrics_source"] = "confirmed"
            target_phrase["lyrics_confirmed"] = True
            target_phrase["lyric_alignment"] = {
                "status": "needs_review", "source": "reflow", "level": "line",
                "confidence": "low", "reason": "改词音符分配为合成计划，不是实测字级对齐",
            }

        if req.action in RESING:
            l_check = evaluate_lyrics(
                target_phrase,
                is_lyric_edit=is_lyric_edit,
                next_phrase_start=next_phrase_start,
            )
            if not l_check["ok"]:
                raise HTTPException(422, str(l_check["message"]))
        target_phrase["user_action"] = req.action
        target_phrase["dirty"] = True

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
        dispatch_payload: dict[str, Any] = {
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
        }
        if is_bounded_edit and bounded_plan is not None:
            dispatch_payload["bounded_edit"] = bounded_plan["effective_boundary"]
        try:
            res = orchestrator._dispatch_worker_stage(
                job_type="svs_render",
                payload=dispatch_payload,
                work_dir=proj_dir / "v3" / f"work_resing_{req.phrase_id}",
                progress_cb=lambda _s, _p, _m: None,
                cover_id=cover_id,
            )
        except Exception as exc:
            prefix = "改词未完成（原直出 A 仍可听）" if is_lyric_edit else "单句重做失败（原直出 A 未受影响）"
            raise HTTPException(status_code=422 if is_lyric_edit else 400, detail=f"{prefix}: {exc}") from exc

        candidate = (res.get("candidate_manifest") or {}).get(req.phrase_id)
        skipped = (res.get("skipped_reasons") or {}).get(req.phrase_id)
        if skipped or not candidate or candidate.get("action") != req.action:
            base_msg = skipped or "本次未生成指定候选，已保留直出 A。"
            if is_lyric_edit and "改词未完成" not in base_msg:
                base_msg = f"改词未完成：{base_msg}"
            raise HTTPException(422, base_msg)

        check_phrase = copy.deepcopy(target_phrase)
        if is_bounded_edit and bounded_plan is not None:
            eb = bounded_plan["effective_boundary"]
            candidate = dict(candidate)
            candidate["start"] = float(eb["edit_start_sec"])
            candidate["end"] = float(eb["edit_end_sec"])
            candidate["bounded_edit"] = True
            candidate["effective_boundary"] = eb
            check_phrase["start"] = float(eb["edit_start_sec"])
            check_phrase["end"] = float(eb["edit_end_sec"])

        check_res = _require_candidate(cov, candidate, check_phrase, is_lyric_edit=is_lyric_edit)
        take_rec = _build_take_record(
            cover_id=cover_id,
            phrase_id=req.phrase_id,
            take_id=attempt,
            cand=candidate,
            phrase=check_phrase,
            check_result=check_res,
        )
        if is_bounded_edit and bounded_plan is not None:
            take_rec["bounded_edit"] = True
            take_rec["effective_boundary"] = bounded_plan["effective_boundary"]
            take_rec["score_snapshot"] = copy.deepcopy(target_phrase)
            decision = ((cov.get("decisions") or {}).get("phrases") or {}).get(req.phrase_id) or {}
            if decision.get("choice") == "B":
                take_rec["accepted_parent"] = {
                    key: decision.get(key) for key in ("take_id", "candidate_wav", "content_digest")
                }
            layers = _take_layers(cov, proj, req.phrase_id, take_rec, target_phrase)
            window = (min(r["start"] for r in layers), max(r["end"] for r in layers))
            from app.services.v3_audio_splice import splice_candidates_onto_direct_a

            preview_path = Path(dispatch_payload["cache_dir"]) / "bounded_audition.wav"
            splice_candidates_onto_direct_a(
                direct_vocal_a_path=Path(artifacts["direct_vocal_a"]), replacements=layers,
                output_path=preview_path, source_window=window, decision_order=True,
            )
            take_rec["audition"] = {
                "start": window[0], "end": window[1], "wav_path": str(preview_path),
                "content_digest": file_sha256_digest(preview_path, prefix_len=0),
            }
        manifest = dict(artifacts.get("candidate_manifest") or {})
        manifest[req.phrase_id] = take_rec
        artifacts["candidate_manifest"] = manifest
        takes_map = copy.deepcopy(artifacts.get("candidate_takes") or {})
        takes_map.setdefault(req.phrase_id, {})[attempt] = take_rec
        artifacts["candidate_takes"] = takes_map
        preview_map = dict(artifacts.get("preview_takes") or {})
        preview_map[req.phrase_id] = attempt
        artifacts["preview_takes"] = preview_map
        (artifacts.get("refine_skipped_reasons") or {}).pop(req.phrase_id, None)
        if res.get("phrase_traces") and req.phrase_id in res["phrase_traces"]:
            p_traces = dict(artifacts.get("phrase_traces") or {})
            tr = copy.deepcopy(res["phrase_traces"][req.phrase_id])
            tr["take_id"] = attempt
            tr["candidate_check"] = check_res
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

        # Generating a bounded preview must not commit its words ahead of the audio.
        # Preserve the original full-phrase missing-lyrics confirmation workflow.
        if is_bounded_edit or ((cov.get("decisions") or {}).get("phrases") or {}).get(req.phrase_id):
            score["phrases"][target_idx] = baseline
        display_phrase = score["phrases"][target_idx]
        # Ensure diagnostics contains an entry for this phrase so Review UI shows it immediately
        diagnostics = copy.deepcopy(cov.get("diagnostics") or [])
        existing_diag = next((d for d in diagnostics if str(d.get("phrase_id")) == req.phrase_id), None)
        if existing_diag is None:
            new_diag: dict[str, Any] = {
                "phrase_id": req.phrase_id,
                "start": float(target_phrase.get("start") or 0.0),
                "end": float(target_phrase.get("end") or 0.0),
                "lyrics": str(display_phrase.get("new_lyrics") or display_phrase.get("orig_lyrics") or ""),
                "issue_type": "manual_resing",
                "reason": f"手动指定重做（{req.action}）",
                "severity": "medium",
                "suggested_action": req.action,
                "flagged": True,
                "candidate_ready": req.phrase_id in manifest,
            }
            if check_res.get("a_needs_review"):
                new_diag["a_needs_review"] = True
                new_diag["a_review_reason"] = str(check_res.get("a_review_reason") or "直出 A 异常，请复核")
            diagnostics.append(new_diag)
        else:
            existing_diag["lyrics"] = display_phrase.get("new_lyrics") or display_phrase.get("orig_lyrics") or ""
            existing_diag["flagged"] = True
            existing_diag["suggested_action"] = req.action
            existing_diag["candidate_ready"] = req.phrase_id in manifest
            if check_res.get("a_needs_review"):
                existing_diag["a_needs_review"] = True
                existing_diag["a_review_reason"] = str(check_res.get("a_review_reason") or "直出 A 异常，请复核")

        try:
            updated = repo.update_v3_cover(
                cover_id,
                expected_version=req.expected_version if req.expected_version is not None else cov["version"],
                bump_version=True,
                artifacts=artifacts,
                diagnostics=diagnostics,
                project_score=score,
                append_log={"level": "info", "message": f"单句 {req.phrase_id} 已生成新候选 B ({req.action}, take={attempt[:8]})，直出 A 未覆盖"},
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        assert updated is not None
        return {
            "ok": True,
            "take_id": attempt,
            "check_result": check_res,
            "a_needs_review": bool(check_res.get("a_needs_review")),
            "candidate": manifest.get(req.phrase_id),
            "cover": _attach_cover_view_fields(repo, updated, include_score=True),
        }

    @router.post("/covers/{cover_id}/export")
    def api_v3_export_cover(cover_id: str, req: V3ExportRequest) -> dict[str, Any]:
        """Compose selected A/B decisions into a brand-new versioned WAV (never overwriting direct A) or rollback."""
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        if req.expected_version is not None and req.expected_version != cov["version"]:
            raise HTTPException(409, "任务已更新，请刷新后重试。")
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
            try:
                updated = repo.update_v3_cover(
                    cover_id,
                    expected_version=cov["version"],
                    bump_version=True,
                    artifacts=artifacts,
                    append_log={"level": "info", "message": f"已回退当前导出版本至 v{req.rollback_version}"},
                )
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            assert updated is not None
            return {"ok": True, "export": target_v, "cover": _attach_cover_view_fields(repo, updated, include_score=True)}

        if not direct_a or not Path(direct_a).is_file():
            raise HTTPException(status_code=400, detail="基础直出 A 尚未生成，无法导出")

        proj = repo.get_project(cov["project_id"])
        proj_dir = Path((proj or {}).get("project_dir") or (dirs["projects"] / cov["project_id"]))
        exports_dir = Path(req.output_dir).expanduser().resolve() if req.output_dir.strip() else (proj_dir / "v3" / "exports")
        exports_dir.mkdir(parents=True, exist_ok=True)

        next_ver = (max((int(v.get("version", 0)) for v in export_versions), default=1) + 1)

        from app.services.v3_audio_splice import splice_candidates_onto_direct_a

        decisions_map = (cov.get("decisions") or {}).get("phrases") or {}
        replacements: list[dict[str, Any]] = []
        for pid, dec in decisions_map.items():
            if dec.get("choice") == "B":
                dec_take_id = dec.get("take_id")
                take_rec, take_phrase = _resolve_take_for_phrase(
                    cov,
                    proj,
                    pid,
                    dec_take_id,
                    legacy_wav_hint="" if dec_take_id is not None else str(dec.get("candidate_wav") or ""),
                )
                # Enforce decision's recorded digest if present (detects tampering even on legacy entries)
                dec_digest = str(dec.get("content_digest") or "").strip()
                if dec_digest:
                    actual_d = file_sha256_digest(take_rec.get("wav_path"), prefix_len=0)
                    if not actual_d or actual_d != dec_digest:
                        raise HTTPException(422, f"乐句 {pid} 已采用候选文件摘要不匹配（可能被篡改），请改选 A 或重新生成。")
                for layer in _take_layers(cov, proj, pid, take_rec, take_phrase):
                    replacements.append({**layer, "phrase_id": pid})

        # The database version only advances on publication. Concurrent attempts may
        # calculate the same vN but neither may render over the other's WAV files.
        # Allocate an exclusive directory under the requested export destination.
        attempt_dir = Path(tempfile.mkdtemp(prefix=f"{cov['id']}_v{next_ver}_", dir=exports_dir))
        out_path = attempt_dir / f"{cov['id']}_v{next_ver}.wav"
        published = False
        try:
            splice_info = splice_candidates_onto_direct_a(
                direct_vocal_a_path=Path(direct_a),
                replacements=replacements,
                output_path=out_path,
                decision_order=True,
            )
            final_export_path = out_path
            true_peak_readback: dict[str, Any] | None = None
            if req.export_mode == "master_mix":
                mix_out_path = attempt_dir / f"{cov['id']}_v{next_ver}_mix.wav"
                mix_res = orchestrator._dispatch_worker_stage(
                    job_type="auto_mix",
                    payload={
                        "vocal_path": str(out_path),
                        "instrumental_path": str(artifacts.get("instrumental") or cov.get("accompaniment_path") or ""),
                        "backing_harmonies_path": str(artifacts.get("backing_harmonies") or ""),
                        "output_path": str(mix_out_path),
                        "loudness_preset": req.loudness_preset,
                    },
                    work_dir=proj_dir / "v3" / f"work_export_mix_{attempt_dir.name}",
                    progress_cb=lambda _s, _p, _m: None,
                    cover_id=cover_id,
                )
                # The worker may only publish the unique output allocated to this attempt.
                final_export_path = Path(str(mix_res.get("output_path") or mix_out_path))
                if final_export_path.resolve() != mix_out_path.resolve() or mix_out_path.is_symlink() or not mix_out_path.is_file():
                    raise HTTPException(422, "混音未生成本次导出的独立文件。")
                true_peak_readback = mix_res.get("true_peak_readback")

            replaced_ids = list(dict.fromkeys(r["phrase_id"] for r in replacements))
            ver_entry: dict[str, Any] = {
                "version": next_ver,
                "export_mode": req.export_mode,
                "label": req.label.strip()
                or (
                    f"成品混音 v{next_ver}"
                    if req.export_mode == "master_mix"
                    else (f"精修导出 v{next_ver}（替换 {len(replaced_ids)} 句）" if replacements else f"直出导出 v{next_ver}")
                ),
                "path": str(final_export_path),
                "vocal_pcm_path": str(out_path),
                "replaced_phrases": replaced_ids,
                "splice_trace": splice_info.get("trace") or [],
                "seam_check": splice_info.get("seam_check") or {},
                "created_at": utc_now(),
            }
            if true_peak_readback is not None:
                ver_entry["true_peak_readback"] = true_peak_readback
            export_versions.append(ver_entry)
            artifacts["export_versions"] = export_versions
            artifacts["active_export_path"] = str(final_export_path)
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

            try:
                updated = repo.update_v3_cover(
                    cover_id,
                    expected_version=cov["version"],
                    bump_version=True,
                    status="completed",
                    artifacts=artifacts,
                    append_log={"level": "info", "message": f"已导出新版本 v{next_ver}（替换 {len(replaced_ids)} 句，原始 A 保持只读）"},
                )
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            assert updated is not None
            published = True
            return {"ok": True, "export": ver_entry, "cover": _attach_cover_view_fields(repo, updated, include_score=True)}
        finally:
            if not published:
                # Only remove the unique directory owned by this failed attempt.
                # Never unlink a path read from prior export/worker metadata.
                shutil.rmtree(attempt_dir, ignore_errors=True)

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
    def api_v3_stream_audio(
        cover_id: str,
        slot: str,
        request: Request,
        phrase_id: str = Query(""),
        take_id: str = Query(""),
        take: str = Query(""),
    ) -> Response:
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
            eff_take_id = take_id.strip() or take.strip() or None
            project = repo.get_project(cov["project_id"]) or {}
            take_rec, take_phrase = _resolve_take_for_phrase(cov, project, phrase_id, eff_take_id)
            _take_layers(cov, project, phrase_id, take_rec, take_phrase)
            audition = take_rec.get("audition")
            if audition:
                _verify_take_integrity(audition)
            p = str((audition or take_rec).get("wav_path") or "")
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

    # ------------------------------------------------------------------
    # V3.1 Q10 Local Curated Song Library (Independent toggle, strictly local)
    # ------------------------------------------------------------------
    _LIBRARY_FILE_FIELDS = (
        "source_audio_path",
        "lead_dry_path",
        "lead_raw_path",
        "backing_harmonies_path",
        "instrumental_path",
    )

    def _require_library_enabled() -> None:
        settings = repo.get_settings()
        if settings.get("v3_library_enabled", True) is False:
            raise HTTPException(status_code=503, detail="本地精修曲库已通过独立开关关闭，可在设置中重新启用。")

    def _validate_local_path(raw: str, field_name: str, *, required: bool = False) -> str:
        val = str(raw or "").strip()
        if not val:
            if required:
                raise HTTPException(status_code=422, detail=f"缺少必填本地文件路径：{field_name}")
            return ""
        low = val.lower()
        if low.startswith(("http://", "https://", "ftp://", "s3://", "gs://")):
            raise HTTPException(status_code=422, detail=f"本地曲库禁止使用远程 URL，仅支持本机已授权文件：{field_name}")
        p = Path(val).expanduser()
        if not p.is_file():
            raise HTTPException(status_code=422, detail=f"本地音频文件不存在 ({field_name}): {val}")
        return str(p.resolve())

    def _compute_library_digests(paths_map: dict[str, str]) -> dict[str, Any]:
        digests: dict[str, Any] = {}
        for k, raw in paths_map.items():
            if not raw:
                continue
            p = Path(raw)
            if p.is_file():
                st = p.stat()
                digests[k] = {
                    "sha256": file_sha256_digest(p, prefix_len=0),
                    "size_bytes": int(st.st_size),
                    "mtime": round(float(st.st_mtime), 3),
                }
        return digests

    def _extract_timeline_and_lyrics(lead_dry_path: str, score: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        timeline: dict[str, Any] = {"phrase_count": len(score.get("phrases") or [])}
        if lead_dry_path and Path(lead_dry_path).is_file():
            try:
                info = sf.info(lead_dry_path)
                timeline["sample_rate"] = int(info.samplerate)
                timeline["frames"] = int(info.frames)
                timeline["duration_sec"] = round(float(info.frames) / float(info.samplerate), 3) if info.samplerate > 0 else 0.0
            except Exception:
                pass
        confirmed_lyrics: list[dict[str, Any]] = []
        for p in score.get("phrases") or []:
            confirmed_lyrics.append(
                {
                    "phrase_id": str(p.get("id") or ""),
                    "start": float(p.get("start") or 0.0),
                    "end": float(p.get("end") or 0.0),
                    "text": str(p.get("new_lyrics") or p.get("orig_lyrics") or ""),
                    "lyrics_source": str(p.get("lyrics_source") or ""),
                    "lyrics_confirmed": bool(p.get("lyrics_confirmed")),
                }
            )
        f0 = dict(score.get("f0_reference") or {})
        return timeline, confirmed_lyrics, f0

    def _attach_library_health(song: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(song)

        def _check_ver(ver: dict[str, Any] | None) -> dict[str, Any] | None:
            if not isinstance(ver, dict):
                return ver
            digests = ver.get("file_digests") or {}
            status_map: dict[str, dict[str, Any]] = {}
            overall = "ok"
            for field in _LIBRARY_FILE_FIELDS:
                raw_p = str(ver.get(field) or "").strip()
                if not raw_p:
                    continue
                p = Path(raw_p)
                expected = str((digests.get(field) or {}).get("sha256") or "")
                if not p.is_file():
                    status_map[field] = {
                        "path": raw_p,
                        "status": "missing",
                        "expected_digest": expected,
                        "actual_digest": "",
                    }
                    overall = "missing"
                else:
                    actual = file_sha256_digest(p, prefix_len=0)
                    if expected and actual != expected:
                        status_map[field] = {
                            "path": raw_p,
                            "status": "changed",
                            "expected_digest": expected,
                            "actual_digest": actual,
                        }
                        if overall != "missing":
                            overall = "changed"
                    else:
                        status_map[field] = {
                            "path": raw_p,
                            "status": "ok",
                            "expected_digest": expected,
                            "actual_digest": actual,
                        }
            ver["file_status"] = status_map
            ver["overall_health"] = overall
            return ver

        out["current_version"] = _check_ver(out.get("current_version"))
        out["versions"] = [_check_ver(v) for v in (out.get("versions") or [])]
        return out

    @router.get("/library/enabled")
    def api_v3_get_library_enabled() -> dict[str, Any]:
        enabled = bool(repo.get_settings().get("v3_library_enabled", True))
        return {"ok": True, "library_enabled": enabled}

    @router.put("/library/enabled")
    def api_v3_set_library_enabled(enabled: bool = Query(...)) -> dict[str, Any]:
        repo.set_setting("v3_library_enabled", bool(enabled))
        return {"ok": True, "library_enabled": bool(enabled)}

    @router.get("/library")
    def api_v3_list_library(limit: int = Query(100, ge=1, le=200)) -> dict[str, Any]:
        enabled = bool(repo.get_settings().get("v3_library_enabled", True))
        if not enabled:
            return {"ok": True, "library_enabled": False, "songs": []}
        songs = [_attach_library_health(s) for s in repo.list_song_library_entries(limit=limit)]
        return {"ok": True, "library_enabled": True, "songs": songs}

    @router.get("/library/{song_id}")
    def api_v3_get_library_song(song_id: str) -> dict[str, Any]:
        _require_library_enabled()
        song = repo.get_song_library_entry(song_id)
        if song is None:
            raise HTTPException(status_code=404, detail="未找到该本地曲库记录")
        return {"ok": True, "song": _attach_library_health(song)}

    @router.post("/library")
    def api_v3_save_library_song(req: V3LibrarySaveRequest) -> dict[str, Any]:
        _require_library_enabled()
        paths_map = {
            "source_audio_path": _validate_local_path(req.source_audio_path, "source_audio_path"),
            "lead_dry_path": _validate_local_path(req.lead_dry_path, "lead_dry_path", required=True),
            "lead_raw_path": _validate_local_path(req.lead_raw_path, "lead_raw_path"),
            "backing_harmonies_path": _validate_local_path(req.backing_harmonies_path, "backing_harmonies_path"),
            "instrumental_path": _validate_local_path(req.instrumental_path, "instrumental_path"),
        }
        digests = _compute_library_digests(paths_map)
        timeline, confirmed_lyrics, f0 = _extract_timeline_and_lyrics(paths_map["lead_dry_path"], req.score or {})
        song = repo.create_song_library_entry(
            title=req.title,
            source_origin=req.source_origin or "local_authorized",
            license_note=req.license_note,
            musical_key=req.musical_key,
            source_audio_path=paths_map["source_audio_path"] or paths_map["lead_dry_path"],
            lead_dry_path=paths_map["lead_dry_path"],
            lead_raw_path=paths_map["lead_raw_path"],
            backing_harmonies_path=paths_map["backing_harmonies_path"],
            instrumental_path=paths_map["instrumental_path"],
            timeline=timeline,
            confirmed_lyrics=confirmed_lyrics,
            f0=f0,
            score=req.score or {},
            file_digests=digests,
            note=req.note,
        )
        return {"ok": True, "song": _attach_library_health(song)}

    @router.post("/library/from_cover/{cover_id}")
    def api_v3_save_library_from_cover(cover_id: str, req: V3LibraryFromCoverRequest) -> dict[str, Any]:
        _require_library_enabled()
        cov = repo.get_v3_cover(cover_id)
        if cov is None:
            raise HTTPException(status_code=404, detail="Cover task not found")
        artifacts = cov.get("artifacts") or {}
        lead_dry_raw = str(artifacts.get("lead_dry") or "")
        if not lead_dry_raw or not Path(lead_dry_raw).is_file():
            raise HTTPException(status_code=422, detail="当前任务尚未生成有效主唱干声 lead_dry，无法入库。")
        proj = repo.get_project(cov["project_id"]) or {}
        paths_map = {
            "source_audio_path": _validate_local_path(str(cov.get("source_audio_path") or ""), "source_audio_path"),
            "lead_dry_path": _validate_local_path(lead_dry_raw, "lead_dry_path", required=True),
            "lead_raw_path": _validate_local_path(str(artifacts.get("lead_raw") or ""), "lead_raw_path"),
            "backing_harmonies_path": _validate_local_path(str(artifacts.get("backing_harmonies") or ""), "backing_harmonies_path"),
            "instrumental_path": _validate_local_path(
                str(artifacts.get("instrumental") or cov.get("accompaniment_path") or ""), "instrumental_path"
            ),
        }
        digests = _compute_library_digests(paths_map)
        lead_digest = (digests.get("lead_dry_path") or {}).get("sha256") or ""
        score = _library_score_from_cover(cov, proj, lead_digest)
        timeline, confirmed_lyrics, f0 = _extract_timeline_and_lyrics(paths_map["lead_dry_path"], score)
        timeline["guide_binding"] = _library_binding(lead_digest, score, confirmed_lyrics, cover_id)
        song = repo.create_song_library_entry(
            title=req.title.strip() or cov["title"],
            source_origin="local_authorized",
            license_note=req.license_note.strip() or "用户本地已授权素材",
            musical_key=req.musical_key.strip(),
            source_audio_path=paths_map["source_audio_path"] or paths_map["lead_dry_path"],
            lead_dry_path=paths_map["lead_dry_path"],
            lead_raw_path=paths_map["lead_raw_path"],
            backing_harmonies_path=paths_map["backing_harmonies_path"],
            instrumental_path=paths_map["instrumental_path"],
            timeline=timeline,
            confirmed_lyrics=confirmed_lyrics,
            f0=f0,
            score=score,
            file_digests=digests,
            source_cover_id=cover_id,
            note=req.note,
        )
        return {"ok": True, "song": _attach_library_health(song)}

    @router.post("/library/{song_id}/relocate")
    def api_v3_relocate_library_files(song_id: str, req: V3LibraryRelocateRequest) -> dict[str, Any]:
        _require_library_enabled()
        song = repo.get_song_library_entry(song_id)
        if song is None:
            raise HTTPException(status_code=404, detail="未找到该本地曲库记录")
        cur_ver = song.get("current_version") or {}
        if not req.files:
            raise HTTPException(status_code=422, detail="请提供至少一个待重定位的本地文件路径。")

        new_paths = {f: str(cur_ver.get(f) or "") for f in _LIBRARY_FILE_FIELDS}
        old_digests = cur_ver.get("file_digests") or {}
        relocation_summary: dict[str, str] = {}

        for field, raw_new in req.files.items():
            if field not in _LIBRARY_FILE_FIELDS:
                raise HTTPException(status_code=422, detail=f"不支持重定位字段：{field}")
            resolved_new = _validate_local_path(raw_new, field, required=True)
            new_sha = file_sha256_digest(Path(resolved_new), prefix_len=0)
            old_sha = str((old_digests.get(field) or {}).get("sha256") or "")
            if old_sha and new_sha != old_sha:
                if not req.allow_modified:
                    raise HTTPException(
                        status_code=409,
                        detail=f"文件 {field} 内容摘要与原版本不一致（非单纯移动），请确认后传 allow_modified=true。",
                    )
                relocation_summary[field] = "changed_content"
            else:
                relocation_summary[field] = "moved_exact"
            new_paths[field] = resolved_new

        new_digests = _compute_library_digests(new_paths)
        updated = repo.add_song_library_version(
            song_id,
            source_audio_path=new_paths["source_audio_path"],
            lead_dry_path=new_paths["lead_dry_path"],
            lead_raw_path=new_paths["lead_raw_path"],
            backing_harmonies_path=new_paths["backing_harmonies_path"],
            instrumental_path=new_paths["instrumental_path"],
            file_digests=new_digests,
            note=req.note or "本地文件重定位",
        )
        return {"ok": True, "relocation": relocation_summary, "song": _attach_library_health(updated)}

    @router.post("/library/{song_id}/rollback")
    def api_v3_rollback_library_song(song_id: str, req: V3LibraryRollbackRequest) -> dict[str, Any]:
        _require_library_enabled()
        try:
            updated = repo.rollback_song_library_version(song_id, req.version)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "song": _attach_library_health(updated)}

    @router.post("/library/{song_id}/create_cover")
    def api_v3_create_cover_from_library(song_id: str, req: V3LibraryCreateCoverRequest) -> dict[str, Any]:
        """Create a fresh voice cover reusing curated stems, confirmed lyrics & F0 without re-separating or re-transcribing."""
        _require_library_enabled()
        song = repo.get_song_library_entry(song_id)
        if song is None:
            raise HTTPException(status_code=404, detail="未找到该本地曲库记录")
        hydrated = _attach_library_health(song)
        target_ver = hydrated.get("current_version")
        if req.version is not None:
            target_ver = next((v for v in (hydrated.get("versions") or []) if int(v["version"]) == int(req.version)), None)
        if target_ver is None:
            raise HTTPException(status_code=404, detail="未找到指定的曲库版本")

        lead_status = (target_ver.get("file_status") or {}).get("lead_dry_path") or {}
        if lead_status.get("status") == "missing" or not Path(str(target_ver.get("lead_dry_path") or "")).is_file():
            raise HTTPException(
                status_code=422,
                detail="曲库主唱干声文件缺失（可能已被移动或删除），请先执行文件重定位。",
            )
        if lead_status.get("status") == "changed" and not req.allow_changed_files:
            raise HTTPException(
                status_code=409,
                detail="检测到曲库主唱干声文件内容已发生变更（摘要不匹配），请核对文件或确认允许使用变更后的文件。",
            )

        # A health override acknowledges a changed file; it cannot assert what was sung.
        lead_digest = str(lead_status.get("actual_digest") or "")
        if not lead_digest:
            raise HTTPException(422, _LIBRARY_GUIDE_ERROR)
        origin_id = target_ver.get("source_cover_id")
        if origin_id:
            binding = (target_ver.get("timeline") or {}).get("guide_binding")
            expected = _library_binding(lead_digest, target_ver.get("score") or {},
                                        target_ver.get("confirmed_lyrics") or [], origin_id)
            if binding is None:
                # Old from-cover rows stored no guide provenance. Recover only if
                # the original unedited source still independently matches this snapshot.
                src = repo.get_v3_cover(origin_id)
                src_lead = ((src or {}).get("artifacts") or {}).get("lead_dry")
                src_proj = repo.get_project(src["project_id"]) if src else None
                v1 = next((v for v in song.get("versions") or [] if v.get("version") == 1), {})
                birth_digest = ((v1.get("file_digests") or {}).get("lead_dry_path") or {}).get("sha256")
                if (not src_proj or birth_digest != lead_digest or lead_status.get("expected_digest") != lead_digest
                        or file_sha256_digest(src_lead, prefix_len=0) != lead_digest):
                    raise HTTPException(422, _LIBRARY_GUIDE_ERROR)
                clean_score = _library_score_from_cover(src, src_proj, lead_digest)
                _, clean_lyrics, _ = _extract_timeline_and_lyrics(src_lead, clean_score)
                if _library_binding(lead_digest, clean_score, clean_lyrics, origin_id) != expected:
                    raise HTTPException(422, _LIBRARY_GUIDE_ERROR)
            elif binding != expected:
                raise HTTPException(422, _LIBRARY_GUIDE_ERROR)

        model_id = req.model_id
        if not model_id:
            models = repo.list_models()
            default_m = next((m for m in models if m.get("is_default")), models[0] if models else None)
            model_id = default_m["id"] if default_m else None
        model = repo.get_model(model_id) if model_id else None
        saved_preset = repo.get_v3_model_preset(model_id) if model_id else {}
        merged_preset = {**DEFAULT_V3_PRESET, **saved_preset, **(req.preset or {})}

        lead_dry_path = str(target_ver["lead_dry_path"])
        inst_path = str(target_ver.get("instrumental_path") or "")
        proj_id = f"prj_{uuid.uuid4().hex[:10]}"
        proj_dir = dirs["projects"] / proj_id
        proj_dir.mkdir(parents=True, exist_ok=True)
        model_suffix = f" · {model['name']}" if model and model.get("name") else ""
        title = req.title.strip() or f"{song['title']}{model_suffix}"

        proj = repo.create_project(
            project_id=proj_id,
            name=title,
            source_audio_path=lead_dry_path,
            model_id=model_id,
            project_dir=str(proj_dir),
        )
        reused_score = copy.deepcopy(target_ver.get("score") or {})
        has_reused_phrases = bool(isinstance(reused_score.get("phrases"), list) and reused_score["phrases"])
        if has_reused_phrases:
            repo.update_project(proj["id"], score=reused_score)

        # Seed ONLY stem/library metadata; NEVER copy prior voice's direct_vocal_a, candidates, or decisions!
        seed_artifacts: dict[str, Any] = {
            "library_song_id": song_id,
            "library_song_version": int(target_ver["version"]),
            "library_reused_stems": True,
            "library_input_sha256": lead_digest,
            "library_reused_score": has_reused_phrases,
            "lead_dry": lead_dry_path,
        }
        for opt_k, db_k in (
            ("lead_raw", "lead_raw_path"),
            ("backing_harmonies", "backing_harmonies_path"),
            ("instrumental", "instrumental_path"),
        ):
            opt_p = str(target_ver.get(db_k) or "").strip()
            if opt_p and Path(opt_p).is_file():
                seed_artifacts[opt_k] = opt_p

        lyrics_text = "\n".join(
            str(item.get("text") or "")
            for item in (target_ver.get("confirmed_lyrics") or [])
            if str(item.get("text") or "").strip()
        )
        cover, _ = repo.create_v3_cover(
            project_id=proj["id"],
            title=title,
            input_mode="dry_vocal",
            detected_input_mode="dry_vocal",
            auto_refine=bool(req.auto_refine),
            model_id=model_id,
            preset=merged_preset,
            source_audio_path=lead_dry_path,
            accompaniment_path=inst_path if (inst_path and Path(inst_path).is_file()) else "",
            lyrics_text=lyrics_text,
            stages=make_initial_stages(bool(req.auto_refine), align_lyrics=has_reused_phrases or bool(lyrics_text.strip())),
        )
        cover = repo.update_v3_cover(
            cover["id"],
            artifacts=seed_artifacts,
            append_log={
                "level": "info",
                "message": f"从本地精修曲库「{song['title']}」v{target_ver['version']} 复用干轨与已确认校对，使用目标音色重新换声",
            },
        )
        assert cover is not None
        voice_run = repo.record_song_voice_run(
            song_id=song_id,
            song_version=int(target_ver["version"]),
            model_id=model_id,
            model_name=str((model or {}).get("name") or ""),
            cover_id=cover["id"],
        )
        orchestrator.enqueue_cover(cover["id"])
        view = _attach_cover_view_fields(repo, cover, include_score=True)
        v3_hub.publish_threadsafe({"type": "v3_cover_update", "cover": view})
        return {"ok": True, "voice_run": voice_run, "cover": view}

    @router.delete("/library/{song_id}")
    def api_v3_delete_library_song(song_id: str) -> dict[str, Any]:
        _require_library_enabled()
        deleted = repo.delete_song_library_entry(song_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="未找到该本地曲库记录")
        return {"ok": True, "deleted": True}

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
