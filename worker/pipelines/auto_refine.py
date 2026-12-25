"""M3-02 Automatic Phrase-Level Local Refine Pipeline for VCA-Studio V3.

Routes ONLY flagged phrases by diagnostic action (`clean_local`, `rvc_retry`, `resing_f0`,
`resing_midi`), capped to at most 1 candidate B per phrase by default, batched by action type,
with quality gates and strict read-only preservation of direct vocal A.
"""

from __future__ import annotations

import copy
import uuid
from pathlib import Path
from typing import Any, Callable

import soundfile as sf

from vca_candidate import RESING, evaluate_candidate, evaluate_lyrics, retry_params
from vca_trace import (
    build_audio_checkpoint,
    build_not_applicable_checkpoint,
    file_sha256_digest,
    is_diagnostics_trace_enabled,
    localize_first_fault,
)

from worker.pipelines.svs_render import _has_soulx_backend, run_svs_render_pipeline

ProgressCallback = Callable[[str, float, str, str], None]


def _build_span(wav_path: Path, start_sec: float, end_sec: float) -> dict[str, Any]:
    try:
        info = sf.info(str(wav_path))
        sr = int(info.samplerate)
        s0 = max(0, int(round(max(0.0, start_sec) * sr)))
        return {"sr": sr, "start_sample": s0, "end_sample_exclusive": s0 + int(info.frames)}
    except Exception:
        return {"sr": None, "start_sample": None, "end_sample_exclusive": None}


def run_v3_local_refine_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Generate isolated B candidates ONLY for flagged phrases, batching by action type."""
    score = copy.deepcopy(payload.get("score") or {})
    diagnostics = copy.deepcopy(payload.get("diagnostics") or [])
    candidates_dir = Path(str(payload.get("candidates_dir") or (Path(payload.get("work_dir", ".")) / "candidates"))).expanduser().resolve()
    candidates_dir.mkdir(parents=True, exist_ok=True)
    lead_raw_path = str(payload.get("lead_raw_path") or "")
    full_mix_path = str(payload.get("full_mix_path") or "")
    if lead_raw_path and full_mix_path:
        try:
            if Path(lead_raw_path).expanduser().resolve() == Path(full_mix_path).expanduser().resolve():
                lead_raw_path = ""
        except Exception:
            if lead_raw_path.strip() == full_mix_path.strip():
                lead_raw_path = ""
    reference_vocal_path = str(payload.get("reference_vocal_path") or "")
    direct_vocal_a_path = str(payload.get("direct_vocal_a_path") or "")
    preset = dict(payload.get("preset") or {})
    models_cache_dir = str(payload.get("models_cache_dir") or "")
    device = str(payload.get("device") or "auto")
    model_id = str(payload.get("model_id") or "")
    model_version = str(payload.get("model_version") or "")
    rvc_ckpt = str(payload.get("rvc_checkpoint_path") or "")
    rvc_index = str(payload.get("rvc_index_path") or "")
    diagnostics_trace = is_diagnostics_trace_enabled(payload.get("diagnostics_trace"))
    trace_dir = str(payload.get("trace_dir") or (candidates_dir / "_trace"))

    flagged_diags = [d for d in diagnostics if d.get("flagged")]
    if not flagged_diags:
        if progress_cb:
            progress_cb("local_refine", 100.0, "无问题乐句需要局部修复", "info")
        return {
            "candidate_manifest": {},
            "skipped_reasons": {},
            "diagnostics": diagnostics,
            "phrase_traces": {},
            "direct_only_reason": "",
        }

    phrases_by_id = {str(p.get("id")): p for p in (score.get("phrases") or [])}
    phrase_traces: dict[str, dict[str, Any]] = {}

    def _init_trace(pid: str, phrase: dict[str, Any], diag_item: dict[str, Any], act: str) -> dict[str, Any]:
        p_start = float(diag_item.get("start", phrase.get("start") or 0.0))
        p_end = float(diag_item.get("end", phrase.get("end") or p_start))
        l_text = str(phrase.get("new_lyrics") or phrase.get("orig_lyrics") or "")
        cps: dict[str, Any] = {}
        if lead_raw_path:
            cps["lead_raw"] = build_audio_checkpoint(
                "lead_raw", wav_path=lead_raw_path, start_sec=p_start, end_sec=p_end, backend="separate_raw"
            )
        else:
            cps["lead_raw"] = build_not_applicable_checkpoint("lead_raw", reason="dry_input_no_raw_stem")
        if reference_vocal_path:
            cps["lead_dry"] = build_audio_checkpoint(
                "lead_dry", wav_path=reference_vocal_path, start_sec=p_start, end_sec=p_end, backend="lead_dry"
            )
        if direct_vocal_a_path:
            cps["direct_a"] = build_audio_checkpoint(
                "direct_a", wav_path=direct_vocal_a_path, start_sec=p_start, end_sec=p_end, backend="direct_rvc_a"
            )
        tr = {
            "phrase_id": pid,
            "action": act,
            "start": p_start,
            "end": p_end,
            "lyrics": {
                "source": str(phrase.get("lyrics_source") or ""),
                "text": l_text,
            },
            "checkpoints": cps,
        }
        phrase_traces[pid] = tr
        return tr

    # Group flagged phrases by resolved action (1 candidate B max per phrase by default)
    action_groups: dict[str, list[dict[str, Any]]] = {}
    skipped_reasons: dict[str, str] = {}
    for d in flagged_diags:
        pid = str(d.get("phrase_id") or "")
        phrase = phrases_by_id.get(pid)
        if phrase is None:
            continue
        # Respect explicit user_action over auto suggestion
        act = str(phrase.get("user_action") or d.get("suggested_action") or "keep_direct").strip().lower()
        tr = _init_trace(pid, phrase, d, act)
        if act in RESING:
            l_check = evaluate_lyrics(phrase)
            if not l_check["ok"]:
                skipped_reasons[pid] = str(l_check["message"])
                d["candidate_ready"] = False
                tr["lyrics"]["error"] = str(l_check["message"])
                tr["candidate_check"] = l_check
                tr["checkpoints"]["pre_rvc_guide"] = build_not_applicable_checkpoint(
                    "pre_rvc_guide", reason="blocked_by_lyrics"
                )
                tr.update(localize_first_fault(tr))
                continue
        if act == "keep_direct":
            continue
        # Q06: Route ONLY dereverb-damaged phrases to pre-dereverb lead_raw (never altering full-song A)
        if str(d.get("preferred_source") or "") == "lead_raw" and lead_raw_path and Path(lead_raw_path).is_file():
            phrase["reference_vocal_override"] = lead_raw_path
            phrase["source_tag"] = "lead_raw"
            if isinstance(d.get("source_comparison"), dict):
                phrase["source_alignment"] = d["source_comparison"]
        if act == "rvc_retry":
            # Tune protect & index_rate specifically for post-RVC swallowing recovery
            phrase["rvc_params_override"] = retry_params(preset)
        action_groups.setdefault(act, []).append(d)

    candidate_manifest: dict[str, dict[str, Any]] = {}
    soulx_needed = any(a in ("resing_f0", "resing_midi") for a in action_groups)
    soulx_missing_only = False

    def _run_render_subset(act_name: str, sub_items: list[dict[str, Any]], batch_dir: Path) -> None:
        pids = [str(d["phrase_id"]) for d in sub_items]
        res = run_svs_render_pipeline(
            {
                "score": score,
                "phrase_ids": pids,
                "phrase_actions": {pid: act_name for pid in pids},
                "candidate_only": True,
                "fallback_to_keep_direct_on_error": True,
                "cache_dir": str(batch_dir),
                "output_vocal_path": direct_vocal_a_path or str(batch_dir / "_unused_master.wav"),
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
                "diagnostics_trace": diagnostics_trace,
                "trace_dir": trace_dir,
            }
        )
        skipped_reasons.update(res.get("skipped_reasons") or {})
        raw_manifest = res.get("candidate_manifest") or {}
        svs_traces = res.get("phrase_traces") or {}
        svs_checks = res.get("phrase_checks") or {}
        for d in sub_items:
            pid = str(d["phrase_id"])
            tr = phrase_traces.get(pid)
            if tr is not None and pid in svs_traces:
                tr["checkpoints"].update((svs_traces[pid] or {}).get("checkpoints") or {})
                if (svs_traces[pid] or {}).get("candidate_check"):
                    tr["candidate_check"] = svs_traces[pid]["candidate_check"]
            cand = raw_manifest.get(pid)
            if not cand or pid in skipped_reasons:
                d["candidate_ready"] = False
                if pid not in skipped_reasons:
                    skipped_reasons[pid] = "未能生成有效候选，保留直出 A"
                if tr is not None:
                    if pid in svs_checks:
                        tr["candidate_check"] = svs_checks[pid]
                    tr.update(localize_first_fault(tr))
                continue
            p_start = float(d.get("start", cand.get("start") or 0.0))
            p_end = float(d.get("end", cand.get("end") or p_start))
            exp_dur = max(0.1, p_end - p_start)
            phrase_snap = copy.deepcopy(phrases_by_id.get(pid) or {})
            check_res = evaluate_candidate(
                Path(cand["wav_path"]),
                exp_dur,
                direct_a=direct_vocal_a_path,
                start=p_start,
                phrase=phrase_snap,
                action=act_name,
            )
            if check_res.get("a_needs_review"):
                d["a_needs_review"] = True
                d["a_review_reason"] = str(check_res.get("a_review_reason") or "直出 A 异常，请复核")

            # Q05: For post-RVC swallowing retries (`rvc_retry`), require genuine articulation/energy improvement over A
            if (
                check_res["ok"]
                and act_name == "rvc_retry"
                and str(d.get("issue_type") or "") == "rvc_mumble"
                and direct_vocal_a_path
                and reference_vocal_path
                and Path(direct_vocal_a_path).is_file()
                and Path(reference_vocal_path).is_file()
            ):
                from vca_candidate import evaluate_candidate_improvement
                from worker.pipelines.phrase_diagnostics import (
                    _band_energy_ratio,
                    _load_mono,
                    _rms,
                    _slice_wav,
                    _voiced_activity_ratio,
                )

                src_w, src_sr = _load_mono(reference_vocal_path)
                dir_w, dir_sr = _load_mono(direct_vocal_a_path)
                cand_w, cand_sr = _load_mono(str(cand["wav_path"]))
                src_seg = _slice_wav(src_w, src_sr, p_start, p_end)
                dir_seg = _slice_wav(dir_w, dir_sr, p_start, p_end)
                if cand_w is not None and len(cand_w) > 0 and len(src_seg) > 0 and len(dir_seg) > 0:
                    imp = evaluate_candidate_improvement(
                        issue_type="rvc_mumble",
                        src_hf_ratio=_band_energy_ratio(src_seg, src_sr, 2500.0, 8000.0),
                        a_hf_ratio=_band_energy_ratio(dir_seg, dir_sr, 2500.0, 8000.0),
                        b_hf_ratio=_band_energy_ratio(cand_w, cand_sr, 2500.0, 8000.0),
                        src_va_ratio=_voiced_activity_ratio(src_seg, src_sr),
                        a_va_ratio=_voiced_activity_ratio(dir_seg, dir_sr),
                        b_va_ratio=_voiced_activity_ratio(cand_w, cand_sr),
                        src_rms=_rms(src_seg),
                        a_rms=_rms(dir_seg),
                        b_rms=_rms(cand_w),
                    )
                    check_res["improvement"] = imp
                    if not imp["improved"]:
                        check_res = {
                            **check_res,
                            "ok": False,
                            "status": "rejected",
                            "code": "no_improvement",
                            "reasons": ["no_improvement"],
                            "message": str(imp["reason"]),
                        }

            if check_res["ok"]:
                take_id = f"take_{uuid.uuid4().hex[:12]}"
                c_path = Path(cand["wav_path"])
                enriched = {
                    **cand,
                    "take_id": take_id,
                    "content_digest": file_sha256_digest(c_path, prefix_len=0),
                    "span": _build_span(c_path, p_start, p_end),
                    "lyrics_snapshot": {
                        "orig_lyrics": str(phrase_snap.get("orig_lyrics") or ""),
                        "new_lyrics": str(phrase_snap.get("new_lyrics") or ""),
                        "lyrics_source": str(phrase_snap.get("lyrics_source") or ""),
                    },
                    "score_snapshot": phrase_snap,
                    "check_result": check_res,
                }
                candidate_manifest[pid] = enriched
                d["candidate_ready"] = True
                if tr is not None:
                    tr["take_id"] = take_id
                    tr["candidate_check"] = check_res
                    tr.update(localize_first_fault(tr))
            else:
                d["candidate_ready"] = False
                skipped_reasons[pid] = str(check_res["message"])
                if tr is not None:
                    tr["candidate_check"] = check_res
                    tr.update(localize_first_fault(tr))

    # Process each action group in batch (single model load per batch, strictly candidate_only=True)
    # Write each run into a unique attempt directory so earlier takes are NEVER overwritten.
    total_groups = max(1, len(action_groups))
    for g_idx, (act, items) in enumerate(action_groups.items()):
        batch_attempt = f"auto_{uuid.uuid4().hex[:12]}"
        batch_dir = candidates_dir / batch_attempt
        batch_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            pct = 10.0 + 80.0 * (g_idx / total_groups)
            progress_cb("local_refine", pct, f"批量生成 {len(items)} 句局部候选（模式: {act}）...", "info")

        try:
            _run_render_subset(act, items, batch_dir)
        except Exception as exc:
            if len(items) > 1:
                # Q03: isolate single-phrase failures so sibling phrases in the batch can still succeed
                for item in items:
                    pid = str(item["phrase_id"])
                    iso_dir = candidates_dir / f"iso_{uuid.uuid4().hex[:10]}"
                    iso_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        _run_render_subset(act, [item], iso_dir)
                    except Exception as sub_exc:
                        item["candidate_ready"] = False
                        skipped_reasons[pid] = f"候选生成失败（保留直出 A）: {sub_exc}"
                        tr = phrase_traces.get(pid)
                        if tr is not None:
                            tr["candidate_check"] = {"ok": False, "code": "render_error", "message": str(sub_exc)}
                            tr.update(localize_first_fault(tr))
            else:
                for d in items:
                    pid = str(d["phrase_id"])
                    d["candidate_ready"] = False
                    skipped_reasons[pid] = f"候选生成失败（保留直出 A）: {exc}"
                    tr = phrase_traces.get(pid)
                    if tr is not None:
                        tr["candidate_check"] = {"ok": False, "code": "render_error", "message": str(exc)}
                        tr.update(localize_first_fault(tr))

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
        "phrase_traces": phrase_traces,
        "direct_only_reason": "SoulX-Singer 权重未就绪，已保留完整直出 A" if soulx_missing_only else "",
    }
