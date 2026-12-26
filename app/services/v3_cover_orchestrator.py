"""VCA-Studio V3 Persistent One-Click Cover Queue Orchestrator (M2-01 / M3 / M4).

Enforces V3 queue guarantees:
  - One song = one parent task (`v3_covers`), strictly serialized on single-GPU FIFO queue.
  - Idempotent submission via `client_request_id` (double-click returns existing task).
  - 5 canonical stages: prepare -> base_convert -> phrase_check -> local_refine -> finalize.
  - Direct vocal A (`direct_vocal_a.wav`) is written atomically and playable immediately after
    `base_convert`, before any auto-refine runs.
  - Closing `auto_refine` skips Whisper/SOME/SOFA/SoulX completely.
  - Cancellation stops only that task and rejects any late worker completion events.
  - Restart recovery verifies completed stage output files on disk and resumes from the
    first missing/incomplete stage without re-running verified stages.
"""

from __future__ import annotations

import copy
import os
import queue
import shutil
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from app.db.repo import SQLiteRepo, utc_now
from app.services.v3_attempt_history import group_attempt_history

V3_STAGES: tuple[str, ...] = (
    "prepare",
    "base_convert",
    "phrase_check",
    "local_refine",
    "finalize",
)

STAGE_LABELS: dict[str, str] = {
    "prepare": "素材准备",
    "base_convert": "基础换声",
    "phrase_check": "逐句检查",
    "local_refine": "局部修复",
    "finalize": "结果整理",
}

DEFAULT_V3_PRESET: dict[str, Any] = {
    "transpose_semitones": 0,
    "index_rate": 0.70,
    "protect": 0.33,
    "rms_mix_rate": 0.80,
    "filter_radius": 3,
    "output_dir": "",
}


def make_initial_stages(auto_refine: bool = True, *, align_lyrics: bool = False) -> dict[str, dict[str, Any]]:
    stages: dict[str, dict[str, Any]] = {}
    for st in V3_STAGES:
        skipped = not auto_refine and (st == "local_refine" or (st == "phrase_check" and not align_lyrics))
        stages[st] = {
            "status": "skipped" if skipped else "pending",
            "label": STAGE_LABELS[st],
            "output_path": "",
            "started_at": "",
            "finished_at": "",
            "error": "",
        }
    return stages


def _needs_lyric_score(cover: dict[str, Any]) -> bool:
    return bool(str(cover.get("lyrics_text") or "").strip() or
                (cover.get("artifacts") or {}).get("library_reused_score"))


def _skip_without_refine(stage: str, cover: dict[str, Any]) -> bool:
    return not cover["auto_refine"] and (
        stage == "local_refine" or
        (stage == "phrase_check" and not _needs_lyric_score(cover))
    )


def resolve_local_dry_vocal(
    cover: dict[str, Any],
    artifacts: dict[str, Any] | None = None,
    proj: dict[str, Any] | None = None,
) -> str:
    """Resolve the local dry vocal path without EVER falling back to a full-song mix."""
    art = artifacts if isinstance(artifacts, dict) else (cover.get("artifacts") or {})
    for cand in (
        art.get("lead_dry"),
        ((proj or {}).get("stems") or {}).get("lead_dry"),
    ):
        if cand and Path(str(cand)).is_file():
            return str(cand)

    eff_mode = str(
        art.get("effective_input_mode")
        or cover.get("detected_input_mode")
        or cover.get("input_mode")
        or ""
    ).strip().lower()
    if eff_mode in ("dry_vocal", "verified_guide"):
        src = str(cover.get("source_audio_path") or "")
        if src and Path(src).is_file():
            return src
    # Q06 hard rule: NEVER substitute a full-song mix as local dry vocal!
    return ""


def detect_audio_input_mode(audio_path: Path | str) -> dict[str, Any]:
    """Heuristically classify an input audio file as `dry_vocal` or `full_song`.

    Never mutates or denoises the file; returns a reversible suggestion with confidence & reason.
    """
    p = Path(str(audio_path)).expanduser().resolve()
    if not p.is_file():
        return {
            "detected_mode": "dry_vocal",
            "confidence": 0.0,
            "reason": "文件不存在，默认按干声处理",
            "duration_sec": 0.0,
            "sample_rate": 48000,
            "channels": 1,
        }

    name_low = p.name.lower()
    dry_hints = ("干声", "人声", "lead_dry", "vocal", "acapella", "dry", "ace", "guide")
    full_hints = ("整曲", "原曲", "full", "mix", "master", "song", "伴奏版", "完整版")

    try:
        info = sf.info(str(p))
        sr = int(info.samplerate)
        channels = int(info.channels)
        duration_sec = round(float(info.frames) / float(sr), 3) if sr > 0 else 0.0

        # Read up to 20 seconds from the middle for lightweight spectral/stereo analysis
        max_frames = min(int(info.frames), sr * 20)
        start_frame = max(0, (int(info.frames) - max_frames) // 2)
        wav, _ = sf.read(str(p), start=start_frame, frames=max_frames, dtype="float32")
    except Exception as exc:
        return {
            "detected_mode": "dry_vocal",
            "confidence": 0.25,
            "reason": f"无法解析音频头 ({exc})，可手动切换干声/整曲",
            "duration_sec": 0.0,
            "sample_rate": 48000,
            "channels": 1,
        }

    # Check explicit filename cues first
    has_dry_hint = any(h in name_low for h in dry_hints)
    has_full_hint = any(h in name_low for h in full_hints)

    # Compute stereo side ratio & low-bass (<95 Hz) energy ratio
    side_ratio = 0.0
    if wav.ndim == 2 and wav.shape[1] >= 2:
        mid = 0.5 * (wav[:, 0] + wav[:, 1])
        side = 0.5 * (wav[:, 0] - wav[:, 1])
        side_ratio = float(np.sqrt(np.mean(side * side) + 1e-12) / (np.sqrt(np.mean(mid * mid) + 1e-12)))
        mono = mid.astype(np.float32)
    else:
        mono = wav.ravel().astype(np.float32)

    low_bass_ratio = 0.0
    if len(mono) >= 2048:
        step = max(1, len(mono) // 32768)
        sub = mono[::step]
        eff_sr = sr / step
        spec = np.abs(np.fft.rfft(sub * np.hanning(len(sub)))) ** 2
        freqs = np.fft.rfftfreq(len(sub), d=1.0 / eff_sr)
        total_e = float(np.sum(spec) + 1e-12)
        bass_e = float(np.sum(spec[(freqs >= 25.0) & (freqs <= 95.0)]))
        low_bass_ratio = bass_e / total_e

    # Score towards full_song vs dry_vocal
    full_score = 0.0
    reasons: list[str] = []
    if has_dry_hint and not has_full_hint:
        full_score -= 0.45
        reasons.append("文件名包含干声/人声标记")
    elif has_full_hint and not has_dry_hint:
        full_score += 0.45
        reasons.append("文件名包含整曲/原曲标记")

    if channels == 1 or side_ratio < 0.04:
        full_score -= 0.25
        reasons.append("单声道或极窄立体声")
    elif side_ratio > 0.22:
        full_score += 0.35
        reasons.append("立体声场宽（含伴奏特征）")

    if low_bass_ratio > 0.14:
        full_score += 0.35
        reasons.append("低频鼓/贝斯能量明显")
    elif low_bass_ratio < 0.04:
        full_score -= 0.20
        reasons.append("低频底噪极少")

    if full_score >= 0.15:
        mode = "full_song"
        conf = round(min(0.95, 0.55 + full_score * 0.45), 2)
        reason = "已识别为整曲，将先执行三段分离" + (f"（{'、'.join(reasons[:2])}）" if reasons else "")
    else:
        mode = "dry_vocal"
        conf = round(min(0.95, 0.55 + abs(full_score) * 0.45), 2)
        reason = "已识别为干声，跳过分离" + (f"（{'、'.join(reasons[:2])}）" if reasons else "")

    return {
        "detected_mode": mode,
        "confidence": conf,
        "reason": reason,
        "duration_sec": duration_sec,
        "sample_rate": sr,
        "channels": channels,
    }


def compute_audio_peaks(audio_path: Path | str, n_bins: int = 240) -> dict[str, Any]:
    """Compute lightweight normalized peak envelope (`0.0..1.0`) for fast UI waveform rendering."""
    p = Path(str(audio_path)).expanduser().resolve()
    if not p.is_file():
        return {"peaks": [], "duration_sec": 0.0, "sample_rate": 48000}
    wav, sr = sf.read(str(p), dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    n = len(wav)
    dur = float(n) / float(sr) if sr > 0 else 0.0
    if n == 0:
        return {"peaks": [], "duration_sec": 0.0, "sample_rate": int(sr)}
    bins = max(16, min(int(n_bins), n))
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    peaks = [float(np.max(np.abs(wav[edges[i] : max(edges[i] + 1, edges[i + 1])]))) for i in range(bins)]
    mx = max(peaks) if peaks else 0.0
    if mx > 1e-6:
        peaks = [round(min(1.0, v / mx), 4) for v in peaks]
    else:
        peaks = [0.0 for _ in peaks]
    return {"peaks": peaks, "duration_sec": round(dur, 3), "sample_rate": int(sr)}


def _stage_output_valid(stage_info: dict[str, Any]) -> bool:
    if not isinstance(stage_info, dict) or stage_info.get("status") != "succeeded":
        return False
    out_p = str(stage_info.get("output_path") or "").strip()
    if not out_p:
        return True
    p = Path(out_p)
    return p.is_file() and p.stat().st_size > 0


def _atomic_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(str(tmp), str(dst))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


StageRunner = Callable[[str, dict[str, Any], Callable[[str, float, str], None]], dict[str, Any]]


class V3CoverOrchestrator:
    """Persistent FIFO queue executor for V3 one-click covers with restart recovery and cancel guards."""

    def __init__(
        self,
        *,
        repo: SQLiteRepo,
        dirs: dict[str, Path],
        publish_fn: Callable[[dict[str, Any]], None] | None = None,
        stage_runner: StageRunner | None = None,
        auto_recover: bool = True,
    ) -> None:
        self.repo = repo
        self.dirs = dirs
        self._publish = publish_fn or (lambda _evt: None)
        self._stage_runner = stage_runner or self._default_stage_runner
        self._lock = threading.RLock()
        self._cancelled: set[str] = set()
        self._queued_or_running: set[str] = set()
        self._active_dispatches: dict[str, tuple[Any, str]] = {}
        self._queue: queue.Queue[str] = queue.Queue()
        self._worker_thread = threading.Thread(
            target=self._fifo_loop,
            daemon=True,
            name="vca-v3-cover-fifo",
        )
        self._worker_thread.start()
        if auto_recover:
            self.recover_unfinished_covers()

    def _emit(self, cover: dict[str, Any] | None) -> None:
        if cover is not None:
            self._publish({"type": "v3_cover_update", "cover": cover})

    def is_cancelled(self, cover_id: str) -> bool:
        with self._lock:
            if cover_id in self._cancelled:
                return True
        cur = self.repo.get_v3_cover(cover_id)
        return cur is None or cur["status"] == "cancelled"

    def enqueue_cover(self, cover_id: str) -> bool:
        with self._lock:
            if cover_id in self._cancelled or cover_id in self._queued_or_running:
                return False
            self._queued_or_running.add(cover_id)
            self._queue.put(cover_id)
            return True

    def _cancel_flag_file(self, cover_id: str) -> Path | None:
        cov = self.repo.get_v3_cover(cover_id)
        if cov is None:
            return None
        proj = self.repo.get_project(cov["project_id"])
        proj_dir = Path((proj or {}).get("project_dir") or (self.dirs["projects"] / cov["project_id"]))
        return proj_dir / "v3" / ".cancelled"

    def cancel_cover(self, cover_id: str) -> dict[str, Any]:
        active_disp: tuple[Any, str] | None = None
        with self._lock:
            self._cancelled.add(cover_id)
            active_disp = self._active_dispatches.get(cover_id)
        flag_p = self._cancel_flag_file(cover_id)
        if flag_p is not None:
            try:
                flag_p.parent.mkdir(parents=True, exist_ok=True)
                flag_p.write_text("1", encoding="utf-8")
            except Exception:
                pass
        if active_disp is not None:
            disp, active_job_id = active_disp
            try:
                disp.cancel(active_job_id)
            except Exception:
                pass
        updated = self.repo.update_v3_cover(
            cover_id,
            status="cancelled",
            append_log={"level": "warning", "message": "用户已取消该翻唱任务"},
        )
        assert updated is not None
        self._emit(updated)
        return updated

    def retry_cover(self, cover_id: str, *, clear_error: bool = True) -> dict[str, Any]:
        cov = self.repo.get_v3_cover(cover_id)
        if cov is None:
            raise KeyError(f"V3 cover not found: {cover_id}")
        with self._lock:
            self._cancelled.discard(cover_id)
        flag_p = self._cancel_flag_file(cover_id)
        if flag_p is not None:
            try:
                flag_p.unlink(missing_ok=True)
            except Exception:
                pass
        stages = copy.deepcopy(cov.get("stages") or make_initial_stages(cov["auto_refine"]))
        # Keep verified succeeded stages intact; reset failed/running stages to pending
        for st in V3_STAGES:
            s_info = stages.get(st) or {"status": "pending", "label": STAGE_LABELS[st]}
            if s_info.get("status") == "succeeded" and _stage_output_valid(s_info):
                continue
            if _skip_without_refine(st, cov):
                s_info["status"] = "skipped"
            elif s_info.get("status") in ("failed", "running", "needs_track_selection", "skipped"):
                s_info["status"] = "pending"
                s_info["error"] = ""
            stages[st] = s_info

        updated = self.repo.update_v3_cover(
            cover_id,
            status="queued",
            stages=stages,
            error="" if clear_error else cov["error"],
            error_detail={} if clear_error else cov["error_detail"],
            append_log={"level": "info", "message": "从首个未完成阶段恢复排队执行（已保留已完成产物）"},
        )
        assert updated is not None
        self._emit(updated)
        self.enqueue_cover(cover_id)
        return updated

    def recover_unfinished_covers(self) -> list[str]:
        """Inspect SQLite on startup and re-enqueue interrupted `queued`/`running`/`ready_a` covers."""
        recovered: list[str] = []
        for cov in reversed(self.repo.list_v3_covers(limit=200)):
            if cov["status"] in ("queued", "running", "ready_a"):
                stages = copy.deepcopy(cov.get("stages") or make_initial_stages(cov["auto_refine"]))
                for st in V3_STAGES:
                    info = stages.get(st)
                    if isinstance(info, dict) and info.get("status") == "running":
                        if not _stage_output_valid(info):
                            info["status"] = "pending"
                self.repo.update_v3_cover(
                    cov["id"],
                    reject_if_cancelled=True,
                    status="queued",
                    stages=stages,
                    append_log={"level": "info", "message": "服务重启：核对磁盘产物并自动恢复未完成阶段"},
                )
                if self.enqueue_cover(cov["id"]):
                    recovered.append(cov["id"])
        return recovered

    def wait_until_idle(self, timeout: float = 15.0) -> bool:
        """Helper for deterministic tests: wait until FIFO queue drains."""
        import time

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                empty = self._queue.empty() and not self._queued_or_running
            if empty:
                return True
            time.sleep(0.02)
        return False

    def _fifo_loop(self) -> None:
        while True:
            cover_id = self._queue.get()
            try:
                self._process_cover(cover_id)
            except Exception as exc:
                # Never allow the FIFO thread to die
                try:
                    self.repo.update_v3_cover(
                        cover_id,
                        reject_if_cancelled=True,
                        status="failed",
                        error=f"队列执行异常: {exc}",
                        append_log={"level": "error", "message": f"队列执行异常: {exc}"},
                    )
                except Exception:
                    pass
            finally:
                with self._lock:
                    self._queued_or_running.discard(cover_id)
                self._queue.task_done()

    def _process_cover(self, cover_id: str) -> None:
        if self.is_cancelled(cover_id):
            return
        cov = self.repo.get_v3_cover(cover_id)
        if cov is None or cov["status"] == "cancelled":
            return

        stages = copy.deepcopy(cov.get("stages") or make_initial_stages(cov["auto_refine"]))
        artifacts = copy.deepcopy(cov.get("artifacts") or {})
        diagnostics = copy.deepcopy(cov.get("diagnostics") or [])

        stage_progress_base = {
            "prepare": 10.0,
            "base_convert": 40.0,
            "phrase_check": 65.0,
            "local_refine": 85.0,
            "finalize": 96.0,
        }

        updated = self.repo.update_v3_cover(
            cover_id,
            reject_if_cancelled=True,
            status="running",
            append_log={"level": "info", "message": "开始按阶段串行处理（单卡一次仅加载一个重模型）"},
        )
        if updated is None:
            return
        self._emit(updated)

        for st in V3_STAGES:
            if self.is_cancelled(cover_id):
                return

            s_info = stages.get(st) or {"status": "pending", "label": STAGE_LABELS[st]}
            if _skip_without_refine(st, cov):
                s_info["status"] = "skipped"
                stages[st] = s_info
                continue

            # Restart recovery guarantee: skip already verified stages on disk
            if s_info.get("status") == "succeeded" and _stage_output_valid(s_info):
                continue

            s_info["status"] = "running"
            s_info["started_at"] = utc_now()
            s_info["error"] = ""
            stages[st] = s_info

            u_start = self.repo.update_v3_cover(
                cover_id,
                reject_if_cancelled=True,
                current_stage=st,
                progress=stage_progress_base[st] - 5.0,
                stages=stages,
                append_log={"level": "info", "message": f"进入阶段：{STAGE_LABELS[st]} ({st})"},
            )
            if u_start is None:
                return
            self._emit(u_start)

            def _stage_progress(sub_stage: str, pct: float, msg: str) -> None:
                if self.is_cancelled(cover_id):
                    return
                # Map stage-local pct (0..100) into overall window
                lo = stage_progress_base[st] - 5.0
                hi = stage_progress_base[st] + 15.0
                overall = min(98.0, lo + (hi - lo) * max(0.0, min(100.0, pct)) / 100.0)
                u_p = self.repo.update_v3_cover(
                    cover_id,
                    reject_if_cancelled=True,
                    progress=round(overall, 1),
                    append_log={"level": "info", "message": f"[{sub_stage}] {msg}"},
                )
                self._emit(u_p)

            # Refresh latest cover snapshot before running stage
            latest_cov = self.repo.get_v3_cover(cover_id)
            if latest_cov is None or latest_cov["status"] == "cancelled":
                return

            try:
                stage_res = self._stage_runner(st, latest_cov, _stage_progress)
            except Exception as exc:
                if self.is_cancelled(cover_id):
                    return

                err_detail = exc.to_dict() if hasattr(exc, "to_dict") and callable(exc.to_dict) else {}
                # Recoverable stem ambiguity -> pause in needs_track_selection
                if st == "prepare" and err_detail.get("recoverable") and err_detail.get("candidates"):
                    s_info["status"] = "failed"
                    s_info["error"] = str(exc)
                    stages[st] = s_info
                    u_sel = self.repo.update_v3_cover(
                        cover_id,
                        reject_if_cancelled=True,
                        status="needs_track_selection",
                        current_stage=st,
                        stages=stages,
                        error=str(exc),
                        error_detail=err_detail,
                        append_log={"level": "warning", "message": f"需要选择音轨：{exc}"},
                    )
                    self._emit(u_sel)
                    return

                # Graceful degradation if auto-refine fails AFTER direct vocal A succeeded!
                if st in ("phrase_check", "local_refine") and artifacts.get("direct_vocal_a") and Path(artifacts["direct_vocal_a"]).is_file():
                    s_info["status"] = "failed"
                    s_info["error"] = str(exc)
                    stages[st] = s_info
                    artifacts["refine_skipped_reason"] = str(exc)
                    artifacts.setdefault("active_export_path", artifacts["direct_vocal_a"])
                    u_deg = self.repo.update_v3_cover(
                        cover_id,
                        reject_if_cancelled=True,
                        status="completed_direct_only",
                        current_stage="finalize",
                        progress=100.0,
                        stages=stages,
                        artifacts=artifacts,
                        error=f"已完成直接换声，精修未执行：{exc}",
                        append_log={"level": "warning", "message": f"精修阶段降级，已保留完整直出 A：{exc}"},
                    )
                    self._emit(u_deg)
                    return

                # Hard failure before A is ready
                s_info["status"] = "failed"
                s_info["error"] = str(exc)
                stages[st] = s_info
                u_fail = self.repo.update_v3_cover(
                    cover_id,
                    reject_if_cancelled=True,
                    status="failed",
                    current_stage=st,
                    stages=stages,
                    error=str(exc),
                    error_detail=err_detail,
                    append_log={"level": "error", "message": f"阶段 {STAGE_LABELS[st]} 失败：{exc}"},
                )
                self._emit(u_fail)
                return

            # Reject late completion event if cancelled while stage was executing!
            if self.is_cancelled(cover_id):
                return

            s_info["status"] = "succeeded"
            s_info["finished_at"] = utc_now()
            if stage_res.get("output_path"):
                s_info["output_path"] = str(stage_res["output_path"])
            stages[st] = s_info

            if isinstance(stage_res.get("artifacts"), dict):
                artifacts.update(stage_res["artifacts"])
                if st == "local_refine" and isinstance(artifacts.get("candidate_manifest"), dict):
                    from vca_trace import file_sha256_digest

                    proj_for_snap = self.repo.get_project(cov["project_id"]) or {}
                    phrases_by_id = {
                        str(p.get("id")): p for p in ((proj_for_snap.get("score") or {}).get("phrases") or [])
                    }
                    takes_map = copy.deepcopy(artifacts.get("candidate_takes") or {})
                    preview_map = dict(artifacts.get("preview_takes") or {})
                    for pid_k, c_item in list(artifacts["candidate_manifest"].items()):
                        if not isinstance(c_item, dict):
                            continue
                        tid = str(c_item.get("take_id") or "").strip()
                        if not tid:
                            continue
                        wav_p = str(c_item.get("wav_path") or "")
                        digest = str(c_item.get("content_digest") or "") or file_sha256_digest(wav_p, prefix_len=0)
                        p_snap = copy.deepcopy(c_item.get("score_snapshot") or phrases_by_id.get(pid_k) or {})
                        rec = {
                            **c_item,
                            "take_id": tid,
                            "cover_id": cover_id,
                            "phrase_id": pid_k,
                            "content_digest": digest,
                            "lyrics_snapshot": c_item.get("lyrics_snapshot")
                            or {
                                "orig_lyrics": str(p_snap.get("orig_lyrics") or ""),
                                "new_lyrics": str(p_snap.get("new_lyrics") or ""),
                                "lyrics_source": str(p_snap.get("lyrics_source") or ""),
                            },
                            "score_snapshot": p_snap,
                            "created_at": str(c_item.get("created_at") or utc_now()),
                        }
                        artifacts["candidate_manifest"][pid_k] = rec
                        takes_map.setdefault(pid_k, {})[tid] = rec
                        preview_map[pid_k] = tid
                    if takes_map:
                        artifacts["candidate_takes"] = takes_map
                    if preview_map:
                        artifacts["preview_takes"] = preview_map
            if "diagnostics" in stage_res and isinstance(stage_res["diagnostics"], list):
                diagnostics = stage_res["diagnostics"]

            next_status = "running"
            if st == "base_convert" and artifacts.get("direct_vocal_a"):
                # Direct vocal A is playable immediately while refine continues!
                next_status = "ready_a" if cov["auto_refine"] or _needs_lyric_score(cov) else "running"

            # Sync stems/score back to linked V2 project for seamless V2 Workbench interoperability
            proj = self.repo.get_project(cov["project_id"])
            if proj is not None and isinstance(stage_res.get("project_stems"), dict):
                stems = dict(proj.get("stems") or {})
                stems.update(stage_res["project_stems"])
                self.repo.update_project(cov["project_id"], stems=stems)
            if proj is not None and isinstance(stage_res.get("project_score"), dict):
                self.repo.update_project(cov["project_id"], score=stage_res["project_score"])

            u_done = self.repo.update_v3_cover(
                cover_id,
                reject_if_cancelled=True,
                status=next_status,
                current_stage=st,
                progress=stage_progress_base[st] + 10.0 if st != "finalize" else 100.0,
                stages=stages,
                artifacts=artifacts,
                diagnostics=diagnostics,
                append_log={"level": "info", "message": f"完成阶段：{STAGE_LABELS[st]}"},
            )
            if u_done is None:
                return
            self._emit(u_done)

            # Handle direct_only soft signal from local_refine (e.g. SoulX not installed)
            if stage_res.get("direct_only_reason"):
                artifacts["refine_skipped_reason"] = str(stage_res["direct_only_reason"])
                artifacts.setdefault("active_export_path", artifacts.get("direct_vocal_a", ""))
                u_do = self.repo.update_v3_cover(
                    cover_id,
                    reject_if_cancelled=True,
                    status="completed_direct_only",
                    current_stage="finalize",
                    progress=100.0,
                    stages=stages,
                    artifacts=artifacts,
                    error=f"已完成直接换声，精修未执行：{stage_res['direct_only_reason']}",
                    append_log={"level": "warning", "message": f"已完成直接换声，精修未执行：{stage_res['direct_only_reason']}"},
                )
                self._emit(u_do)
                return

        if self.is_cancelled(cover_id):
            return

        flagged = [d for d in diagnostics if d.get("flagged")]
        final_status = "needs_review" if (cov["auto_refine"] and flagged) else "completed"
        if not artifacts.get("active_export_path") and artifacts.get("direct_vocal_a"):
            artifacts["active_export_path"] = artifacts["direct_vocal_a"]

        u_final = self.repo.update_v3_cover(
            cover_id,
            reject_if_cancelled=True,
            status=final_status,
            current_stage="finalize",
            progress=100.0,
            stages=stages,
            artifacts=artifacts,
            diagnostics=diagnostics,
            append_log={
                "level": "info",
                "message": (
                    f"处理完成：{len(flagged)} 句建议对比试听"
                    if final_status == "needs_review"
                    else "翻唱生成完成，可直接播放或导出 WAV"
                ),
            },
        )
        self._emit(u_final)

    # ------------------------------------------------------------------
    # Default Stage Runner (strictly dispatches via ComputeDispatcher -> isolated Worker subprocess, Red Line #10)
    # ------------------------------------------------------------------
    def _dispatch_worker_stage(
        self,
        *,
        job_type: str,
        payload: dict[str, Any],
        work_dir: Path,
        progress_cb: Callable[[str, float, str], None],
        cover_id: str,
    ) -> dict[str, Any]:
        from app.dispatchers.base import create_dispatcher
        from app.services.offline_manifest import is_offline_mode

        effective_payload = dict(payload)
        local_only = bool(effective_payload.pop("_local_lyrics_only", False))
        node = self.repo.get_active_compute_node()
        if local_only:
            node = self.repo.get_compute_node("node_local")
            if not node or node.get("node_type") != "local":
                raise RuntimeError("本地歌词对齐需要可用的本机计算节点")
        settings = self.repo.get_settings()
        if is_offline_mode(settings) and node.get("node_type") != "local":
            local_node = self.repo.get_compute_node("node_local")
            if local_node is not None:
                node = local_node

        dispatcher = create_dispatcher(node)
        work_dir.mkdir(parents=True, exist_ok=True)
        if is_offline_mode(settings):
            effective_payload["offline_mode"] = True
        import uuid

        job_id = f"{cover_id}_{job_type}_{uuid.uuid4().hex[:6]}"
        job_spec = {
            "job_id": job_id,
            "job_type": job_type,
            "payload": effective_payload,
            "work_dir": str(work_dir),
            "models_cache_dir": str(self.dirs["models_cache"]),
            "device": str((node.get("config") or {}).get("device") or "auto"),
        }
        with self._lock:
            self._active_dispatches[cover_id] = (dispatcher, job_id)
        try:
            res = dispatcher.submit(
                job_spec,
                progress_cb=lambda s, p, m, _l="info": progress_cb(s, p, m),
            )
        finally:
            with self._lock:
                if self._active_dispatches.get(cover_id) == (dispatcher, job_id):
                    self._active_dispatches.pop(cover_id, None)
        if not res.get("ok"):
            err_msg = str(res.get("error") or f"Worker stage {job_type} failed")
            err_detail = res.get("error_detail") or {}
            exc = RuntimeError(err_msg)
            if isinstance(err_detail, dict) and err_detail:
                setattr(exc, "to_dict", lambda d=err_detail: d)
            raise exc
        return dict(res.get("output") or {})

    def _default_stage_runner(
        self,
        stage: str,
        cover: dict[str, Any],
        progress_cb: Callable[[str, float, str], None],
    ) -> dict[str, Any]:
        from app.services.offline_manifest import is_offline_mode

        proj = self.repo.get_project(cover["project_id"])
        proj_dir = Path((proj or {}).get("project_dir") or (self.dirs["projects"] / cover["project_id"]))
        v3_dir = proj_dir / "v3"
        v3_dir.mkdir(parents=True, exist_ok=True)
        stems_dir = proj_dir / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        models_cache_dir = str(self.dirs["models_cache"])
        preset = {**DEFAULT_V3_PRESET, **(cover.get("preset") or {})}
        artifacts = dict(cover.get("artifacts") or {})
        offline_mode = is_offline_mode(self.repo.get_settings())

        if stage == "prepare":
            if bool(artifacts.get("library_reused_stems")):
                lib_lead = Path(str(artifacts.get("lead_dry") or cover.get("source_audio_path") or "")).expanduser().resolve()
                if not lib_lead.is_file():
                    raise FileNotFoundError(f"曲库主唱干声文件缺失，请先重定位后再试: {lib_lead}")
                lead_dry = stems_dir / "lead_dry.wav"
                _atomic_copy(lib_lead, lead_dry)
                proj_stems: dict[str, str] = {"lead_dry": str(lead_dry)}
                out_artifacts: dict[str, Any] = {
                    "effective_input_mode": "dry_vocal",
                    "lead_dry": str(lead_dry),
                    "skipped_separation": True,
                    "reused_from_library": True,
                }
                for opt_k in ("lead_raw", "backing_harmonies", "instrumental"):
                    raw_p = str(artifacts.get(opt_k) or "").strip()
                    if raw_p and Path(raw_p).is_file():
                        dst_p = stems_dir / f"{opt_k}{Path(raw_p).suffix or '.wav'}"
                        _atomic_copy(Path(raw_p), dst_p)
                        proj_stems[opt_k] = str(dst_p)
                        out_artifacts[opt_k] = str(dst_p)
                progress_cb("prepare", 100.0, "已复用本地曲库干轨（跳过分离）")
                return {"output_path": str(lead_dry), "artifacts": out_artifacts, "project_stems": proj_stems}

            src = Path(cover["source_audio_path"]).expanduser().resolve()
            if not src.is_file():
                raise FileNotFoundError(f"输入音频文件不存在: {src}")

            eff_mode = str(cover.get("input_mode") or "auto").strip().lower()
            if bool(preset.get("verified_guide")) or bool(artifacts.get("verified_guide")):
                eff_mode = "verified_guide"
            elif eff_mode == "auto":
                eff_mode = cover.get("detected_input_mode") or detect_audio_input_mode(src)["detected_mode"]

            proj_stems = {}
            out_artifacts = {"effective_input_mode": eff_mode}
            if cover.get("accompaniment_path") and Path(cover["accompaniment_path"]).is_file():
                proj_stems["instrumental"] = str(Path(cover["accompaniment_path"]).expanduser().resolve())
                out_artifacts["instrumental"] = proj_stems["instrumental"]

            if eff_mode in ("dry_vocal", "verified_guide"):
                lead_dry = stems_dir / "lead_dry.wav"
                if src.suffix.lower() == ".wav":
                    _atomic_copy(src, lead_dry)
                else:
                    wav, sr = sf.read(str(src), dtype="float32")
                    tmp = lead_dry.with_suffix(".tmp.wav")
                    sf.write(str(tmp), wav, sr, subtype="PCM_16")
                    os.replace(str(tmp), str(lead_dry))
                proj_stems["lead_dry"] = str(lead_dry)
                out_artifacts["lead_dry"] = str(lead_dry)
                out_artifacts["skipped_separation"] = True
                label = "已校对导唱" if eff_mode == "verified_guide" else "干声素材"
                progress_cb("prepare", 100.0, f"{label}已就绪（跳过分离）")
                return {"output_path": str(lead_dry), "artifacts": out_artifacts, "project_stems": proj_stems}

            saved_mappings = self.repo.list_v3_stem_mappings()
            sep_res = self._dispatch_worker_stage(
                job_type="separate",
                payload={
                    "input_path": str(src),
                    "output_dir": str(stems_dir),
                    "models_cache_dir": models_cache_dir,
                    "stem_overrides": saved_mappings,
                    "offline_mode": offline_mode,
                },
                work_dir=v3_dir / "work_prepare",
                progress_cb=progress_cb,
                cover_id=cover["id"],
            )
            for k in ("vocals_all", "instrumental", "lead_raw", "backing_harmonies", "lead_dry", "reverb_residual"):
                if sep_res.get(k):
                    proj_stems[k] = sep_res[k]
                    out_artifacts[k] = sep_res[k]
            out_artifacts["stem_diagnostics"] = sep_res.get("stem_diagnostics") or {}
            return {"output_path": sep_res["lead_dry"], "artifacts": out_artifacts, "project_stems": proj_stems}

        if stage == "base_convert":
            lead_dry = resolve_local_dry_vocal(cover, artifacts, proj)
            if not lead_dry or not Path(lead_dry).is_file():
                raise FileNotFoundError("缺少干声输入，无法执行基础换声（禁止使用全曲混音替代）")

            if artifacts.get("library_reused_stems"):
                from vca_trace import file_sha256_digest

                expected = artifacts.get("library_input_sha256")
                if not expected or file_sha256_digest(lead_dry, prefix_len=0) != expected:
                    raise ValueError("曲库导唱缺少已验证的版本或内容已变更，已停止换声。请从已核对的曲库版本重新创建任务。")

            direct_a = v3_dir / "direct_vocal_a.wav"
            tmp_a = direct_a.with_suffix(".tmp.wav")
            model = self.repo.get_model(cover["model_id"]) if cover.get("model_id") else None
            ckpt_path = str((model or {}).get("checkpoint_path") or "").strip()
            idx_path = str((model or {}).get("index_path") or "").strip()

            if ckpt_path and Path(ckpt_path).is_file():
                self._dispatch_worker_stage(
                    job_type="rvc_infer",
                    payload={
                        "input_path": str(lead_dry),
                        "output_path": str(tmp_a),
                        "checkpoint_path": ckpt_path,
                        "index_path": idx_path,
                        "f0_up_key": float(preset.get("transpose_semitones", 0)),
                        "index_rate": float(preset.get("index_rate", 0.70)),
                        "protect": float(preset.get("protect", 0.33)),
                        "filter_radius": int(preset.get("filter_radius", 3)),
                        "rms_mix_rate": float(preset.get("rms_mix_rate", 0.80)),
                        "sample_rate": int((model or {}).get("sample_rate") or 48000),
                        "models_cache_dir": models_cache_dir,
                        "offline_mode": offline_mode,
                    },
                    work_dir=v3_dir / "work_base_convert",
                    progress_cb=progress_cb,
                    cover_id=cover["id"],
                )
                os.replace(str(tmp_a), str(direct_a))
            elif os.environ.get("VCA_ALLOW_TEST_FALLBACK", "").strip().lower() in ("1", "true", "yes"):
                _atomic_copy(Path(lead_dry), direct_a)
            else:
                raise FileNotFoundError("未找到可用的 RVC 模型权重文件，请先导入或选择有效的 .pth 模型")

            progress_cb("base_convert", 100.0, "基础换声 A 已生成，可立即试听")
            return {
                "output_path": str(direct_a),
                "artifacts": {
                    "direct_vocal_a": str(direct_a),
                    "active_export_path": str(direct_a),
                },
                "project_stems": {"rendered_lead_vocal": str(direct_a)},
            }

        if stage == "phrase_check":
            lead_dry = resolve_local_dry_vocal(cover, artifacts, proj)
            if not lead_dry:
                raise FileNotFoundError("缺少分离干声 lead_dry，无法执行逐句检查（禁止使用全曲混音替代）")
            direct_a = artifacts.get("direct_vocal_a") or ""
            score_path = proj_dir / "score.json"
            eff_mode = str(artifacts.get("effective_input_mode") or cover.get("detected_input_mode") or cover.get("input_mode") or "").lower()
            full_mix_path = str(cover.get("source_audio_path") or "") if eff_mode == "full_song" else ""

            reused_score = copy.deepcopy((proj or {}).get("score") or {})
            manually_aligned = artifacts.get("lyric_score_source_sha256")
            if manually_aligned:
                from vca_trace import file_sha256_digest
                if file_sha256_digest(lead_dry, prefix_len=0) != manually_aligned:
                    raise ValueError("已对齐歌词的干声来源变化，保留旧结果并停止自动覆盖")
            if (artifacts.get("library_reused_score") or manually_aligned) and isinstance(reused_score.get("phrases"), list) and reused_score["phrases"]:
                score = reused_score
                score["transpose_vocal_semitones"] = int(preset.get("transpose_semitones", 0))
                import json as _json

                score_path.write_text(_json.dumps(score, ensure_ascii=False, indent=2), encoding="utf-8")
                progress_cb("phrase_check", 40.0, "已复用本地校对歌词与 F0（跳过自动识词）")
            else:
                tr_res = self._dispatch_worker_stage(
                    job_type="transcribe_score",
                    payload={
                        "vocal_path": str(lead_dry),
                        "lyrics_text": cover.get("lyrics_text") or "",
                        "_local_lyrics_only": bool(_needs_lyric_score(cover)),
                        "output_score_path": str(score_path),
                        "models_cache_dir": models_cache_dir,
                        "offline_mode": offline_mode,
                    },
                    work_dir=v3_dir / "work_transcribe",
                    progress_cb=progress_cb,
                    cover_id=cover["id"],
                )
                score = tr_res.get("score") or {}
                score["transpose_vocal_semitones"] = int(preset.get("transpose_semitones", 0))

            if not cover["auto_refine"]:
                return {
                    "output_path": str(score_path),
                    "artifacts": {"score_path": str(score_path), "reused_score_from_library": bool(artifacts.get("library_reused_score"))},
                    "diagnostics": [],
                    "project_score": score,
                }

            diag_res = self._dispatch_worker_stage(
                job_type="v3_diagnose",
                payload={
                    "score": score,
                    "source_vocal_path": str(lead_dry),
                    "direct_vocal_path": str(direct_a),
                    "raw_lead_path": str(artifacts.get("lead_raw") or ""),
                    "backing_harmonies_path": str(artifacts.get("backing_harmonies") or ""),
                    "full_mix_path": full_mix_path,
                },
                work_dir=v3_dir / "work_diagnose",
                progress_cb=progress_cb,
                cover_id=cover["id"],
            )
            return {
                "output_path": str(score_path),
                "artifacts": {"score_path": str(score_path), "reused_score_from_library": bool(artifacts.get("library_reused_score"))},
                "diagnostics": diag_res.get("diagnostics") or [],
                "project_score": score,
            }

        if stage == "local_refine":
            from vca_trace import is_diagnostics_trace_enabled

            diagnostics = list(cover.get("diagnostics") or [])
            flagged = [d for d in diagnostics if d.get("flagged")]
            if not flagged:
                progress_cb("local_refine", 100.0, "全部乐句表现稳定，无需局部重唱")
                return {"output_path": "", "artifacts": {"candidate_manifest": {}}}

            model = self.repo.get_model(cover["model_id"]) if cover.get("model_id") else None
            score = (proj or {}).get("score") or {}
            diag_trace_on = is_diagnostics_trace_enabled(settings=self.repo.get_settings())
            lead_dry = resolve_local_dry_vocal(cover, artifacts, proj)
            eff_mode = str(artifacts.get("effective_input_mode") or cover.get("detected_input_mode") or cover.get("input_mode") or "").lower()
            full_mix_path = str(cover.get("source_audio_path") or "") if eff_mode == "full_song" else ""
            prior_history = group_attempt_history(artifacts.get("auto_attempt_history"))
            ref_res = self._dispatch_worker_stage(
                job_type="v3_local_refine",
                payload={
                    "score": score,
                    "diagnostics": diagnostics,
                    "lead_raw_path": str(artifacts.get("lead_raw") or ""),
                    "reference_vocal_path": lead_dry,
                    "full_mix_path": full_mix_path,
                    "direct_vocal_a_path": str(artifacts.get("direct_vocal_a") or ""),
                    "candidates_dir": str(v3_dir / "candidates"),
                    "trace_dir": str(v3_dir / "trace"),
                    "diagnostics_trace": diag_trace_on,
                    "model_id": str((model or {}).get("id") or ""),
                    "model_version": str((model or {}).get("updated_at") or ""),
                    "rvc_checkpoint_path": str((model or {}).get("checkpoint_path") or ""),
                    "rvc_index_path": str((model or {}).get("index_path") or ""),
                    "require_rvc": True,
                    "preset": preset,
                    "models_cache_dir": models_cache_dir,
                    "offline_mode": offline_mode,
                    "prior_attempt_history": prior_history,
                    "prior_attempts_used": int(artifacts.get("auto_attempts_used") or 0),
                    "existing_decisions": (cover.get("decisions") or {}).get("phrases") or {},
                    "cancel_flag_path": str(v3_dir / ".cancelled"),
                },
                work_dir=v3_dir / "work_refine",
                progress_cb=progress_cb,
                cover_id=cover["id"],
            )
            out_art: dict[str, Any] = {
                "candidate_manifest": ref_res.get("candidate_manifest") or {},
                "refine_skipped_reasons": ref_res.get("skipped_reasons") or {},
                "auto_attempt_history": ref_res.get("attempt_history") or prior_history,
                "auto_attempts_used": int(ref_res.get("auto_attempts_used", artifacts.get("auto_attempts_used") or 0)),
            }
            if ref_res.get("phrase_traces"):
                merged_traces = dict(artifacts.get("phrase_traces") or {})
                merged_traces.update(ref_res["phrase_traces"])
                out_art["phrase_traces"] = merged_traces
            return {
                "output_path": str(v3_dir / "candidates"),
                "artifacts": out_art,
                "diagnostics": ref_res.get("diagnostics") or diagnostics,
                "direct_only_reason": ref_res.get("direct_only_reason") or "",
            }

        if stage == "finalize":
            direct_a = artifacts.get("direct_vocal_a") or ""
            export_versions = list(artifacts.get("export_versions") or [])
            if direct_a and Path(direct_a).is_file() and not export_versions:
                export_versions.append(
                    {
                        "version": 1,
                        "label": "直接换声 A（原始只读）",
                        "path": direct_a,
                        "replaced_phrases": [],
                        "created_at": utc_now(),
                    }
                )
            progress_cb("finalize", 100.0, "结果整理完成")
            return {
                "output_path": direct_a,
                "artifacts": {
                    "active_export_path": artifacts.get("active_export_path") or direct_a,
                    "export_versions": export_versions,
                },
            }

        raise ValueError(f"Unknown V3 stage: {stage}")
