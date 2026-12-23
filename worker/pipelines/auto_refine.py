"""M3-02 Automatic Phrase-Level Local Refine Pipeline for VCA-Studio V3.

Routes ONLY flagged phrases by diagnostic action (`clean_local`, `rvc_retry`, `resing_f0`,
`resing_midi`), capped to at most 1 candidate B per phrase by default, batched by action type,
with quality gates and strict read-only preservation of direct vocal A.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from worker.pipelines.svs_render import _has_soulx_backend, run_svs_render_pipeline

ProgressCallback = Callable[[str, float, str, str], None]


def _check_candidate_quality(wav_path: Path, expected_dur_sec: float) -> tuple[bool, str]:
    """Explainable sanity gate on generated candidate B (prevents adopting silent/corrupt clips)."""
    if not wav_path.is_file():
        return False, "候选文件未生成"
    try:
        wav, sr = sf.read(str(wav_path), dtype="float32")
    except Exception as exc:
        return False, f"候选文件不可读: {exc}"
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    if len(wav) == 0 or sr <= 0:
        return False, "候选音频为空"
    dur = len(wav) / float(sr)
    if expected_dur_sec > 0.2 and abs(dur - expected_dur_sec) > max(0.35, expected_dur_sec * 0.30):
        return False, f"候选时长偏离原句过大 ({dur:.2f}s vs {expected_dur_sec:.2f}s)"
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms < 1e-4:
        return False, "候选音频近乎静音，放弃采用"
    peak = float(np.max(np.abs(wav)))
    if not np.isfinite(peak) or peak > 1.5:
        return False, "候选音频存在数值异常/严重削波"
    return True, ""


def run_v3_local_refine_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Generate isolated B candidates ONLY for flagged phrases, batching by action type."""
    score = copy.deepcopy(payload.get("score") or {})
    diagnostics = copy.deepcopy(payload.get("diagnostics") or [])
    candidates_dir = Path(str(payload.get("candidates_dir") or (Path(payload.get("work_dir", ".")) / "candidates"))).expanduser().resolve()
    candidates_dir.mkdir(parents=True, exist_ok=True)
    reference_vocal_path = str(payload.get("reference_vocal_path") or "")
    direct_vocal_a_path = str(payload.get("direct_vocal_a_path") or "")
    preset = dict(payload.get("preset") or {})
    models_cache_dir = str(payload.get("models_cache_dir") or "")
    device = str(payload.get("device") or "auto")
    model_id = str(payload.get("model_id") or "")
    model_version = str(payload.get("model_version") or "")
    rvc_ckpt = str(payload.get("rvc_checkpoint_path") or "")
    rvc_index = str(payload.get("rvc_index_path") or "")

    flagged_diags = [d for d in diagnostics if d.get("flagged")]
    if not flagged_diags:
        if progress_cb:
            progress_cb("local_refine", 100.0, "无问题乐句需要局部修复", "info")
        return {
            "candidate_manifest": {},
            "skipped_reasons": {},
            "diagnostics": diagnostics,
            "direct_only_reason": "",
        }

    phrases_by_id = {str(p.get("id")): p for p in (score.get("phrases") or [])}

    # Group flagged phrases by resolved action (1 candidate B max per phrase by default)
    action_groups: dict[str, list[dict[str, Any]]] = {}
    for d in flagged_diags:
        pid = str(d.get("phrase_id") or "")
        phrase = phrases_by_id.get(pid)
        if phrase is None:
            continue
        # Respect explicit user_action over auto suggestion
        act = str(phrase.get("user_action") or d.get("suggested_action") or "keep_direct").strip().lower()
        if act == "keep_direct":
            continue
        if act == "rvc_retry":
            # Tune protect & index_rate specifically for post-RVC swallowing recovery
            phrase["rvc_params_override"] = {
                "protect": min(0.48, round(float(preset.get("protect", 0.33)) + 0.12, 3)),
                "index_rate": max(0.35, round(float(preset.get("index_rate", 0.70)) - 0.15, 3)),
                "rms_mix_rate": float(preset.get("rms_mix_rate", 0.80)),
            }
        action_groups.setdefault(act, []).append(d)

    candidate_manifest: dict[str, dict[str, Any]] = {}
    skipped_reasons: dict[str, str] = {}
    soulx_needed = any(a in ("resing_f0", "resing_midi") for a in action_groups)
    soulx_missing_only = False

    # Process each action group in batch (single model load per batch, strictly candidate_only=True)
    total_groups = max(1, len(action_groups))
    for g_idx, (act, items) in enumerate(action_groups.items()):
        pids = [str(d["phrase_id"]) for d in items]
        if progress_cb:
            pct = 10.0 + 80.0 * (g_idx / total_groups)
            progress_cb("local_refine", pct, f"批量生成 {len(pids)} 句局部候选（模式: {act}）...", "info")

        try:
            res = run_svs_render_pipeline(
                {
                    "score": score,
                    "phrase_ids": pids,
                    "phrase_actions": {pid: act for pid in pids},
                    "candidate_only": True,
                    "fallback_to_keep_direct_on_error": True,
                    "cache_dir": str(candidates_dir),
                    "output_vocal_path": direct_vocal_a_path or str(candidates_dir / "_unused_master.wav"),
                    "reference_vocal_path": reference_vocal_path,
                    "model_id": model_id,
                    "model_version": model_version,
                    "rvc_checkpoint_path": rvc_ckpt,
                    "rvc_index_path": rvc_index,
                    "index_rate": float(preset.get("index_rate", 0.70)),
                    "protect": float(preset.get("protect", 0.33)),
                    "rms_mix_rate": float(preset.get("rms_mix_rate", 0.80)),
                    "models_cache_dir": models_cache_dir,
                    "device": device,
                }
            )
            skipped_reasons.update(res.get("skipped_reasons") or {})
            raw_manifest = res.get("candidate_manifest") or {}
            for d in items:
                pid = str(d["phrase_id"])
                cand = raw_manifest.get(pid)
                if not cand:
                    d["candidate_ready"] = False
                    if pid not in skipped_reasons:
                        skipped_reasons[pid] = "未能生成有效候选，保留直出 A"
                    continue
                exp_dur = max(0.1, float(d.get("end", 0.0)) - float(d.get("start", 0.0)))
                ok_q, q_reason = _check_candidate_quality(Path(cand["wav_path"]), exp_dur)
                if ok_q:
                    candidate_manifest[pid] = cand
                    d["candidate_ready"] = True
                else:
                    d["candidate_ready"] = False
                    skipped_reasons[pid] = q_reason
        except Exception as exc:
            for d in items:
                pid = str(d["phrase_id"])
                d["candidate_ready"] = False
                skipped_reasons[pid] = f"候选生成失败（保留直出 A）: {exc}"

    if soulx_needed and not candidate_manifest and not _has_soulx_backend(models_cache_dir):
        if any("SoulX-Singer" in r for r in skipped_reasons.values()):
            soulx_missing_only = True

    if progress_cb:
        progress_cb(
            "local_refine",
            100.0,
            f"局部精修完成：生成 {len(candidate_manifest)} 个候选，跳过 {len(skipped_reasons)} 句",
            "info",
        )

    return {
        "candidate_manifest": candidate_manifest,
        "skipped_reasons": skipped_reasons,
        "diagnostics": diagnostics,
        "direct_only_reason": "SoulX-Singer 权重未就绪，已保留完整直出 A" if soulx_missing_only else "",
    }
