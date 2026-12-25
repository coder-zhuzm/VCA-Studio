"""Shared V3.1 phrase-level diagnostic tracing and first-fault localization.

Zero dependency on `app/` or `worker/` (preserves Red Line #10).
Diagnostics file capture is strictly OFF by default; when enabled, only local
phrase intermediate slices are persisted (never full-song copies).
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from vca_candidate import RESING

_TRUE_VALUES = {"1", "true", "yes", "on"}
_ACTIVE_FRAME_SEC = 0.05
_ACTIVE_RMS_THRESHOLD = 0.003

FIRST_FAULT_LABELS: dict[str, str] = {
    "lyrics": "歌词缺失或未确认",
    "source_vocal": "分离前主唱异常",
    "dereverb": "去混响后主唱丢失",
    "direct_a": "直出 A 异常",
    "pre_rvc_guide": "导唱阶段异常（空白或缺失）",
    "stale_cache": "命中旧缓存或过期候选",
    "post_rvc": "RVC 后候选 B 异常或断音",
    "client_playback": "前端播放器加载失败或 422 回退",
    "export_readback": "导出回读异常",
    "unlocalized": "未定位",
}


def is_diagnostics_trace_enabled(
    flag: bool | None = None,
    *,
    settings: dict[str, Any] | None = None,
) -> bool:
    """Return True only when local diagnostics tracing is explicitly enabled (default OFF)."""
    if flag is not None:
        return bool(flag)
    if isinstance(settings, dict) and "diagnostics_trace" in settings:
        return bool(settings.get("diagnostics_trace"))
    return os.environ.get("VCA_DIAGNOSTICS_TRACE", "").strip().lower() in _TRUE_VALUES


def file_sha256_digest(path: str | Path | None, *, prefix_len: int = 16) -> str:
    """Return a SHA-256 hex digest prefix of a file on disk, or empty string if missing."""
    if not path:
        return ""
    try:
        p = Path(str(path)).expanduser().resolve()
        if not p.is_file():
            return ""
        h = hashlib.sha256()
        with p.open("rb") as fh:
            while True:
                chunk = fh.read(262144)
                if not chunk:
                    break
                h.update(chunk)
        hex_str = h.hexdigest()
        return hex_str[:prefix_len] if prefix_len > 0 else hex_str
    except OSError:
        return ""


def samples_sha256_digest(samples: np.ndarray, *, prefix_len: int = 16) -> str:
    """Return a deterministic SHA-256 hex prefix of float32 audio samples."""
    arr = np.ascontiguousarray(np.asarray(samples, dtype=np.float32).ravel())
    hex_str = hashlib.sha256(arr.tobytes()).hexdigest()
    return hex_str[:prefix_len] if prefix_len > 0 else hex_str


def build_not_applicable_checkpoint(
    checkpoint: str,
    *,
    reason: str = "direct_path_no_guide",
    backend: str = "",
) -> dict[str, Any]:
    """Build a checkpoint record for paths where this stage does not apply (e.g. direct RVC without guide)."""
    return {
        "checkpoint": checkpoint,
        "applicable": False,
        "status": "not_applicable",
        "sample_rate": None,
        "start_sample": None,
        "end_sample_exclusive": None,
        "digest": None,
        "active_frame_ratio": None,
        "peak": None,
        "peak_dbfs": None,
        "rms": None,
        "elapsed_ms": 0.0,
        "backend": backend,
        "reason": reason,
        "slice_path": "",
    }


def _compute_active_frame_ratio(mono: np.ndarray, sr: int) -> tuple[float | None, str]:
    if sr <= 0 or mono.size == 0:
        return None, "empty_audio"
    step = max(1, int(round(sr * _ACTIVE_FRAME_SEC)))
    n_frames = len(mono) // step
    if n_frames == 0:
        rms = float(np.sqrt(np.mean(mono * mono)))
        return (1.0 if rms > _ACTIVE_RMS_THRESHOLD else 0.0), ""
    blocks = mono[: n_frames * step].reshape(n_frames, step)
    frame_rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    return round(float(np.mean(frame_rms > _ACTIVE_RMS_THRESHOLD)), 4), ""


def build_audio_checkpoint(
    checkpoint: str,
    *,
    wav_path: str | Path | None = None,
    samples: np.ndarray | None = None,
    sample_rate: int | None = None,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
    backend: str = "",
    elapsed_ms: float | None = None,
    is_phrase_clip: bool = False,
    slice_path: str = "",
) -> dict[str, Any]:
    """Measure one timeline-aligned audio checkpoint without copying full-song audio.

    Records sample_rate, half-open [start_sample, end_sample_exclusive), content digest,
    active_frame_ratio, peak, elapsed_ms, and actual backend. Unmeasurable fields are
    explicitly set to None with a reason.
    """
    t0 = time.perf_counter()
    seg: np.ndarray | None = None
    sr: int | None = int(sample_rate) if sample_rate else None
    start_sample: int | None = None
    end_sample_exclusive: int | None = None

    if samples is not None:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1).astype(np.float32)
        seg = arr.ravel()
        if sr and sr > 0:
            start_sample = max(0, int(round(max(0.0, float(start_sec)) * sr)))
            if is_phrase_clip or float(end_sec) <= float(start_sec):
                end_sample_exclusive = start_sample + int(len(seg))
            else:
                end_sample_exclusive = max(start_sample, int(round(float(end_sec) * sr)))
    elif wav_path:
        p = Path(str(wav_path)).expanduser()
        if not p.is_file():
            measured_ms = round((time.perf_counter() - t0) * 1000.0, 3) if elapsed_ms is None else round(float(elapsed_ms), 3)
            return {
                "checkpoint": checkpoint,
                "applicable": True,
                "status": "missing",
                "sample_rate": None,
                "start_sample": None,
                "end_sample_exclusive": None,
                "digest": None,
                "active_frame_ratio": None,
                "peak": None,
                "peak_dbfs": None,
                "rms": None,
                "elapsed_ms": measured_ms,
                "backend": backend,
                "reason": f"file_missing: {p.name}",
                "slice_path": slice_path,
            }
        try:
            with sf.SoundFile(str(p)) as fh:
                sr = int(fh.samplerate)
                total_frames = int(len(fh))
                if sr <= 0 or total_frames <= 0:
                    raise ValueError("empty_or_invalid_samplerate")
                if is_phrase_clip:
                    raw = fh.read(dtype="float32", always_2d=True)
                    seg = raw.mean(axis=1).astype(np.float32)
                    start_sample = max(0, int(round(max(0.0, float(start_sec)) * sr)))
                    end_sample_exclusive = start_sample + int(len(seg))
                else:
                    s0 = min(total_frames, max(0, int(round(max(0.0, float(start_sec)) * sr))))
                    s1 = (
                        min(total_frames, max(s0, int(round(float(end_sec) * sr))))
                        if float(end_sec) > float(start_sec)
                        else total_frames
                    )
                    fh.seek(s0)
                    raw = fh.read(max(0, s1 - s0), dtype="float32", always_2d=True)
                    seg = raw.mean(axis=1).astype(np.float32) if raw.size else np.zeros(0, dtype=np.float32)
                    start_sample = s0
                    end_sample_exclusive = s0 + int(len(seg))
        except Exception as exc:
            measured_ms = round((time.perf_counter() - t0) * 1000.0, 3) if elapsed_ms is None else round(float(elapsed_ms), 3)
            return {
                "checkpoint": checkpoint,
                "applicable": True,
                "status": "fault",
                "sample_rate": sr,
                "start_sample": start_sample,
                "end_sample_exclusive": end_sample_exclusive,
                "digest": None,
                "active_frame_ratio": None,
                "peak": None,
                "peak_dbfs": None,
                "rms": None,
                "elapsed_ms": measured_ms,
                "backend": backend,
                "reason": f"read_error: {exc}",
                "slice_path": slice_path,
            }
    else:
        measured_ms = round((time.perf_counter() - t0) * 1000.0, 3) if elapsed_ms is None else round(float(elapsed_ms), 3)
        return {
            "checkpoint": checkpoint,
            "applicable": True,
            "status": "unmeasured",
            "sample_rate": sr,
            "start_sample": None,
            "end_sample_exclusive": None,
            "digest": None,
            "active_frame_ratio": None,
            "peak": None,
            "peak_dbfs": None,
            "rms": None,
            "elapsed_ms": measured_ms,
            "backend": backend,
            "reason": "source_not_provided",
            "slice_path": slice_path,
        }

    measured_ms = round((time.perf_counter() - t0) * 1000.0, 3) if elapsed_ms is None else round(float(elapsed_ms), 3)
    if seg is None or seg.size == 0 or not sr or sr <= 0:
        return {
            "checkpoint": checkpoint,
            "applicable": True,
            "status": "fault",
            "sample_rate": sr,
            "start_sample": start_sample,
            "end_sample_exclusive": end_sample_exclusive,
            "digest": None,
            "active_frame_ratio": None,
            "peak": None,
            "peak_dbfs": None,
            "rms": None,
            "elapsed_ms": measured_ms,
            "backend": backend,
            "reason": "empty_slice",
            "slice_path": slice_path,
        }

    if not np.isfinite(seg).all():
        return {
            "checkpoint": checkpoint,
            "applicable": True,
            "status": "fault",
            "sample_rate": sr,
            "start_sample": start_sample,
            "end_sample_exclusive": end_sample_exclusive,
            "digest": samples_sha256_digest(np.nan_to_num(seg, nan=0.0, posinf=0.0, neginf=0.0)),
            "active_frame_ratio": None,
            "peak": None,
            "peak_dbfs": None,
            "rms": None,
            "elapsed_ms": measured_ms,
            "backend": backend,
            "reason": "non_finite_samples",
            "slice_path": slice_path,
        }

    peak = float(np.max(np.abs(seg)))
    rms = float(np.sqrt(np.mean(seg * seg)))
    peak_dbfs = round(float(20.0 * np.log10(peak)), 2) if peak > 1e-12 else None
    active_ratio, ar_reason = _compute_active_frame_ratio(seg, sr)
    digest = samples_sha256_digest(seg)

    status = "ok"
    reason = ar_reason
    if peak > 1.5:
        status = "fault"
        reason = "severe_clipping"
    elif rms < 1e-4 or peak < 1e-4:
        status = "fault"
        reason = "silent_audio"

    return {
        "checkpoint": checkpoint,
        "applicable": True,
        "status": status,
        "sample_rate": sr,
        "start_sample": start_sample,
        "end_sample_exclusive": end_sample_exclusive,
        "digest": digest,
        "active_frame_ratio": active_ratio,
        "peak": round(peak, 6),
        "peak_dbfs": peak_dbfs,
        "rms": round(rms, 6),
        "elapsed_ms": measured_ms,
        "backend": backend,
        "reason": reason,
        "slice_path": slice_path,
    }


def save_local_trace_slice(samples: np.ndarray, sample_rate: int, out_path: Path) -> str:
    """Persist ONLY a phrase-local intermediate WAV slice atomically (caller checks diagnostics switch)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.wav")
    try:
        sf.write(str(tmp_path), np.asarray(samples, dtype=np.float32), int(sample_rate), subtype="PCM_16")
        os.replace(str(tmp_path), str(out_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return str(out_path)


def _is_checkpoint_active(cp: dict[str, Any] | None) -> bool:
    if not isinstance(cp, dict) or not cp.get("applicable", True):
        return False
    if cp.get("status") != "ok":
        return False
    ar = cp.get("active_frame_ratio")
    peak = cp.get("peak")
    return bool((ar is None or float(ar) >= 0.05) and (peak is not None and float(peak) >= 1e-4))


def _is_checkpoint_fault(cp: dict[str, Any] | None) -> bool:
    if not isinstance(cp, dict) or not cp.get("applicable", True):
        return False
    status = cp.get("status")
    if status in ("fault", "missing"):
        return True
    peak = cp.get("peak")
    if peak is not None and float(peak) < 1e-4:
        return True
    return False


def localize_first_fault(trace_record: dict[str, Any]) -> dict[str, Any]:
    """Identify the earliest causal fault stage for a phrase trace, or '未定位' without evidence."""
    action = str(trace_record.get("action") or "").strip().lower()
    lyrics = trace_record.get("lyrics") if isinstance(trace_record.get("lyrics"), dict) else {}
    checkpoints = trace_record.get("checkpoints") if isinstance(trace_record.get("checkpoints"), dict) else {}
    cache_audit = trace_record.get("cache_audit") if isinstance(trace_record.get("cache_audit"), dict) else {}
    cand_check = trace_record.get("candidate_check") if isinstance(trace_record.get("candidate_check"), dict) else {}
    client_pb = trace_record.get("client_playback") if isinstance(trace_record.get("client_playback"), dict) else {}

    def _result(stage: str, code: str, reason: str, evidence: dict[str, Any]) -> dict[str, Any]:
        return {
            "first_fault": stage,
            "first_fault_label": FIRST_FAULT_LABELS.get(stage, "未定位"),
            "code": code,
            "reason": reason,
            "evidence": evidence,
        }

    # 1. Lyrics check (for SVS actions or explicit missing/placeholder lyrics fault)
    l_source = str(lyrics.get("source") or "").strip().lower()
    l_text = str(lyrics.get("text") or "").strip()
    l_err = str(lyrics.get("error") or "").strip()
    is_placeholder = bool(l_text and re.fullmatch(r"啦+", l_text) and l_source not in ("provided", "confirmed"))
    if action in RESING or l_err:
        if l_err or l_source == "missing" or not l_text or is_placeholder:
            return _result(
                "lyrics",
                "lyrics_unconfirmed",
                l_err or "本句缺少可信歌词或仍为未确认占位词，阻止生成 B",
                {"lyrics_source": l_source or "missing", "text": l_text, "action": action},
            )

    # 2. Source separation / dereverb drop
    cp_raw = checkpoints.get("lead_raw")
    cp_dry = checkpoints.get("lead_dry")
    cp_a = checkpoints.get("direct_a")
    cp_guide = checkpoints.get("pre_rvc_guide")
    cp_b = checkpoints.get("candidate_b")
    cp_exp = checkpoints.get("export_readback")

    if _is_checkpoint_active(cp_raw) and _is_checkpoint_fault(cp_dry):
        return _result(
            "dereverb",
            "dereverb_loss",
            "去混响后主唱丢失或近乎静音",
            {"lead_raw": cp_raw, "lead_dry": cp_dry},
        )

    # 3. Pre-RVC guide silent / missing (applicable only for guide-synthesized paths)
    if isinstance(cp_guide, dict) and cp_guide.get("applicable", True) and cp_guide.get("status") not in ("not_applicable", "unmeasured"):
        guide_ratio = cp_guide.get("active_frame_ratio")
        a_active = _is_checkpoint_active(cp_a)
        if _is_checkpoint_fault(cp_guide) or (a_active and guide_ratio is not None and float(guide_ratio) < 0.02):
            return _result(
                "pre_rvc_guide",
                "guide_silent",
                f"进入 RVC 前的导唱异常（{cp_guide.get('reason') or '空白或静音'}）",
                {"pre_rvc_guide": cp_guide, "direct_a": cp_a},
            )

    # 4. Stale cache / take mismatch
    if cache_audit.get("stale_cache"):
        return _result(
            "stale_cache",
            "stale_take",
            str(cache_audit.get("reason") or "命中了旧缓存或过期 take_id"),
            dict(cache_audit),
        )

    # 5. Post-RVC candidate B dropout / silent / check failure
    if cand_check and cand_check.get("ok") is False:
        return _result(
            "post_rvc",
            str(cand_check.get("code") or "new_dropout"),
            str(cand_check.get("message") or "候选 B 校验未通过"),
            {"candidate_check": cand_check, "candidate_b": cp_b, "direct_a": cp_a},
        )
    if isinstance(cp_b, dict) and cp_b.get("applicable", True) and cp_b.get("status") not in ("not_applicable", "unmeasured"):
        b_ratio = cp_b.get("active_frame_ratio")
        a_ratio = cp_a.get("active_frame_ratio") if isinstance(cp_a, dict) else None
        ratio_drop = (
            a_ratio is not None
            and b_ratio is not None
            and float(a_ratio) >= 0.25
            and float(b_ratio) <= float(a_ratio) * 0.45
        )
        if _is_checkpoint_fault(cp_b) or ratio_drop:
            return _result(
                "post_rvc",
                "new_dropout",
                f"RVC 后候选 B 出现断音或静音（active_ratio={b_ratio}, A={a_ratio}）",
                {"candidate_b": cp_b, "direct_a": cp_a},
            )

    # 6. Client playback 422 / media error / fallback to A
    http_status = client_pb.get("http_status")
    media_error = str(client_pb.get("media_error") or "").strip()
    fallback_to_a = bool(client_pb.get("fallback_to_a", False))
    if (http_status is not None and int(http_status) >= 400) or media_error or fallback_to_a:
        return _result(
            "client_playback",
            "playback_error",
            str(client_pb.get("fallback_reason") or media_error or f"播放器请求失败 (HTTP {http_status})"),
            dict(client_pb),
        )

    # 7. Export readback fault
    if isinstance(cp_exp, dict) and cp_exp.get("applicable", True) and cp_exp.get("status") not in ("not_applicable", "unmeasured"):
        if _is_checkpoint_fault(cp_exp):
            return _result(
                "export_readback",
                "export_fault",
                f"导出回读异常（{cp_exp.get('reason') or '音频异常'}）",
                {"export_readback": cp_exp},
            )

    # 8. Direct A itself abnormal
    if isinstance(cp_a, dict) and cp_a.get("applicable", True) and cp_a.get("status") not in ("not_applicable", "unmeasured"):
        if _is_checkpoint_fault(cp_a):
            return _result(
                "direct_a",
                "direct_a_fault",
                f"直出 A 在该区间异常（{cp_a.get('reason') or '音频异常'}）",
                {"direct_a": cp_a},
            )

    # 9. No fault evidence -> explicitly report "未定位"
    return _result(
        "unlocalized",
        "unlocalized",
        "未发现可归因的异常证据",
        {"checkpoints_present": sorted(checkpoints.keys())},
    )
