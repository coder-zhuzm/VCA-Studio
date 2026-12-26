"""M3-02 + Q07 Automatic Phrase-Level Local Refine Pipeline for VCA-Studio V3.

Routes ONLY flagged phrases via the Q07 decision table (`clean_local`, `rvc_retry`, `resing_f0`,
`resing_midi`), enforcing:
  - Zero invocations when no phrase is flagged.
  - Default 1 primary attempt per phrase; serial fallback attempt ONLY if primary fails/is rejected,
    the fallback has genuinely distinct evidence, and both per-phrase and per-cover attempt caps allow.
  - Pre-dispatch budget reservations, including failures/worker loss; compatible with prior attempt history and totals.
  - Structured attempt logs (`input_digest`, `method`, `elapsed_ms`, `status`, `rejection_reason`).
  - Strict preservation of user decisions (`existing_decisions`) and direct vocal A (read-only).
  - Deterministic OOM recovery (`release_vram()`) and cancellation short-circuiting.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

import soundfile as sf

from vca_candidate import FORBIDDEN_RVC_BACKENDS, RESING, evaluate_candidate, evaluate_lyrics, retry_params
from vca_trace import (
    build_audio_checkpoint,
    build_not_applicable_checkpoint,
    file_sha256_digest,
    is_diagnostics_trace_enabled,
    localize_first_fault,
)

from worker.pipelines.svs_render import _has_soulx_backend, run_svs_render_pipeline
from worker.vram_guard import release_vram

ProgressCallback = Callable[[str, float, str, str], None]

DEFAULT_MAX_AUTO_ATTEMPTS_PER_PHRASE = 2
DEFAULT_MAX_AUTO_ATTEMPTS_PER_COVER = 12


class _BudgetWriteError(RuntimeError):
    """A budget persistence error, not a failure that may resubmit a render."""


class _AttemptBudget:
    """Debit actual submissions, not results. A cover owns one candidates directory.

    The orchestrator only persists returned results. Keep a small write-ahead
    ledger here too: a killed worker cannot refund work already sent to SVS.
    BEGIN IMMEDIATE makes checking and claiming the last slots one operation.
    """

    def __init__(self, directory: Path, history: dict, used: int, per_phrase: int, per_cover: int) -> None:
        self.path = directory / ".auto-attempts.sqlite3"
        self.history = history
        self.used = max(0, used, sum(self.count(pid) for pid in history))
        self.per_phrase = per_phrase
        self.per_cover = per_cover
        if self.path.exists():
            with closing(sqlite3.connect(self.path)) as db, db:
                self._sync(db)

    def count(self, pid: str) -> int:
        # A planning skip (e.g. an existing user decision) submits no work.
        return sum(r.get("status") != "skipped" for r in self.history.get(pid, []))

    def _sync(self, db: sqlite3.Connection) -> None:
        db.execute("CREATE TABLE IF NOT EXISTS attempts (slot INTEGER PRIMARY KEY, pid TEXT NOT NULL, record TEXT NOT NULL)")
        known = {r["budget_slot"]: r for rows in self.history.values() for r in rows if "budget_slot" in r}
        for slot, pid, record in db.execute("SELECT slot, pid, record FROM attempts ORDER BY slot"):
            self.used = max(self.used, slot)
            if slot in known:
                known[slot].update(json.loads(record))
            else:
                self.history.setdefault(pid, []).append(json.loads(record))
        self.used = max(self.used, sum(self.count(pid) for pid in self.history))

    def reserve(self, records: dict[str, dict]) -> dict[str, dict]:
        reserved = {}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._sync(db)
            for pid, record in records.items():
                if self.used >= self.per_cover or self.count(pid) >= self.per_phrase:
                    continue
                hist = self.history.setdefault(pid, [])
                self.used += 1
                row = dict(record, budget_slot=self.used, attempt_index=len(hist) + 1, status="submitted")
                db.execute("INSERT INTO attempts VALUES (?, ?, ?)", (self.used, pid, json.dumps(row)))
                hist.append(row)
                reserved[pid] = row
        return reserved

    def finish(self, row: dict, **changes: Any) -> None:
        # Change the original reservation, never append/charge a second attempt.
        updated = dict(row, **changes)
        try:
            with closing(sqlite3.connect(self.path)) as db, db:
                changed = db.execute("UPDATE attempts SET record=? WHERE slot=?", (json.dumps(updated), row["budget_slot"]))
                if changed.rowcount != 1:
                    raise _BudgetWriteError("Automatic attempt reservation disappeared")
        except sqlite3.Error as exc:
            raise _BudgetWriteError("Could not finalize automatic attempt reservation") from exc
        row.update(changes)


def _build_span(wav_path: Path, start_sec: float, end_sec: float) -> dict[str, Any]:
    try:
        info = sf.info(str(wav_path))
        sr = int(info.samplerate)
        s0 = max(0, int(round(max(0.0, start_sec) * sr)))
        return {"sr": sr, "start_sample": s0, "end_sample_exclusive": s0 + int(info.frames)}
    except Exception:
        return {"sr": None, "start_sample": None, "end_sample_exclusive": None}


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda error: out of memory" in msg) or ("cublas_status_alloc_failed" in msg)


def _compute_attempt_input_digest(
    phrase: dict[str, Any],
    *,
    method: str,
    ref_path: str,
    params: dict[str, Any],
) -> str:
    payload = {
        "phrase_id": str(phrase.get("id") or ""),
        "method": method,
        "source_tag": str(phrase.get("source_tag") or "lead_dry"),
        "ref_digest": file_sha256_digest(ref_path, prefix_len=16) if ref_path else "",
        "lyrics": str(phrase.get("new_lyrics") or phrase.get("orig_lyrics") or ""),
        "lyrics_revision": int(phrase.get("lyrics_revision") or 0),
        "params": params,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def plan_phrase_repair_route(
    phrase: dict[str, Any],
    diag_item: dict[str, Any],
    *,
    soulx_available: bool = False,
) -> dict[str, Any]:
    """Select primary and optional distinct fallback repair action according to the Q07 decision table."""
    if not diag_item.get("flagged"):
        return {"primary": "keep_direct", "fallback": None, "reason": "正常乐句，不启动额外渲染"}

    user_act = str(phrase.get("user_action") or "").strip().lower()
    losses = (diag_item.get("metrics") or {}).get("raw_to_dry_integrity") or {}
    if losses.get("intervals") and user_act == "clean_local":
        return {"primary": "keep_direct", "fallback": None, "reason": "上游干声已有局部缺失，禁止自动继续降噪"}
    if user_act:
        return {"primary": user_act, "fallback": None, "reason": "遵循用户显式指定方案"}

    issue = str(diag_item.get("issue_type") or "").strip().lower()
    suggested = str(diag_item.get("suggested_action") or "keep_direct").strip().lower()
    fp_risks = set(diag_item.get("false_positive_risks") or [])
    notes = [n for n in (phrase.get("notes") or []) if n.get("type") != "rest"]
    lyric_ok = bool(evaluate_lyrics(phrase)["ok"])

    if issue == "clean" or suggested == "keep_direct":
        return {"primary": "keep_direct", "fallback": None, "reason": "保留直出 A"}

    if issue == "dereverb_damage" and str(diag_item.get("preferred_source") or "") == "lead_raw":
        return {
            "primary": "rvc_retry",
            "fallback": None,
            "reason": "去混响受损，使用对齐后的前级 lead_raw 仅重跑该句 RVC",
        }

    if issue == "rvc_mumble":
        if ((diag_item.get("metrics") or {}).get("dry_to_direct_integrity") or {}).get("intervals"):
            return {"primary": "rvc_retry", "fallback": None, "reason": "干声有声区局部失声，仅重跑 RVC 并复核"}
        # Primary: conservative RVC retry. Distinct fallback: SoulX F0 ONLY if lyrics valid & SoulX ready & not fast rap.
        fb = "resing_f0" if (lyric_ok and soulx_available and "fast_rap" not in fp_risks) else None
        return {
            "primary": "rvc_retry",
            "fallback": fb,
            "reason": "原干声清晰、换声后吞字：首选仅重跑 RVC，失败且歌词可信时再试 F0 重唱",
        }

    if issue == "source_mumble":
        if not lyric_ok:
            return {"primary": "keep_direct", "fallback": None, "reason": "歌词未确认，禁止自动普通话重唱"}
        fb = "resing_midi" if notes else None
        return {
            "primary": "resing_f0",
            "fallback": fb,
            "reason": "原词明确且发音发闷：首选 F0 重唱，不通过且乐谱可靠时再评估 MIDI",
        }

    if issue == "harmony_bleed":
        if not lyric_ok:
            return {"primary": "keep_direct", "fallback": None, "reason": "歌词未确认，保留直出 A"}
        if suggested == "resing_midi":
            return {"primary": "resing_midi", "fallback": None, "reason": "和声串音污染音高，使用 MIDI 重唱"}
        fb = "resing_midi" if notes else None
        return {"primary": "resing_f0", "fallback": fb, "reason": "和声串音残留：首选 F0 重唱，必要时回退 MIDI"}

    if issue == "octave_jump":
        if suggested == "resing_midi" and lyric_ok and notes:
            return {"primary": "resing_midi", "fallback": None, "reason": "双证据确认跳八度，使用 MIDI 重唱"}
        return {"primary": "keep_direct", "fallback": None, "reason": "音高异常证据不足或缺少可靠乐谱，保留直出 A"}

    if issue == "inter_phrase_noise":
        return {"primary": "clean_local", "fallback": None, "reason": "句缘残响，执行温和局部衰减"}

    if bool(phrase.get("lyric_modified")):
        return {"primary": "resing_midi", "fallback": None, "reason": "明确改词，优先使用 MIDI 重唱"}

    return {"primary": suggested, "fallback": None, "reason": f"按诊断建议执行 {suggested}"}


def run_v3_local_refine_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Generate isolated B candidates ONLY for flagged phrases with Q07 routing, budget caps, and cancel/OOM guards."""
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
    rvc_ckpt = str(payload.get("rvc_checkpoint_path") or "").strip()
    rvc_index = str(payload.get("rvc_index_path") or "").strip()
    if rvc_index and not Path(rvc_index).is_file():
        rvc_index = ""
    require_rvc = bool(payload.get("require_rvc", True))
    diagnostics_trace = is_diagnostics_trace_enabled(payload.get("diagnostics_trace"))
    trace_dir = str(payload.get("trace_dir") or (candidates_dir / "_trace"))

    # Q07 cross-restart budget persistence & user-decision preservation
    attempt_history: dict[str, list[dict[str, Any]]] = copy.deepcopy(payload.get("prior_attempt_history") or {})
    max_per_phrase = max(1, int(payload.get("max_auto_attempts_per_phrase") or DEFAULT_MAX_AUTO_ATTEMPTS_PER_PHRASE))
    max_per_cover = max(1, int(payload.get("max_auto_attempts_per_cover") or DEFAULT_MAX_AUTO_ATTEMPTS_PER_COVER))
    budget = _AttemptBudget(
        candidates_dir, attempt_history, int(payload.get("prior_attempts_used") or 0), max_per_phrase, max_per_cover
    )
    existing_decisions = payload.get("existing_decisions") if isinstance(payload.get("existing_decisions"), dict) else {}
    cancel_flag_path = str(payload.get("cancel_flag_path") or "").strip()
    cancel_check = payload.get("cancel_check")

    def _is_cancelled() -> bool:
        if callable(cancel_check):
            try:
                if bool(cancel_check()):
                    return True
            except Exception:
                pass
        if cancel_flag_path and Path(cancel_flag_path).is_file():
            return True
        return False

    flagged_diags = [d for d in diagnostics if d.get("flagged")]
    if not flagged_diags:
        if progress_cb:
            progress_cb("local_refine", 100.0, "无问题乐句需要局部修复", "info")
        return {
            "candidate_manifest": {},
            "skipped_reasons": {},
            "diagnostics": diagnostics,
            "phrase_traces": {},
            "attempt_history": attempt_history,
            "auto_attempts_used": budget.used,
            "cancelled": False,
            "direct_only_reason": "",
        }

    # P0-01: Never run local refine without a valid RVC checkpoint when require_rvc=True,
    # otherwise original singer audio or raw guide vocals could leak into refined outputs.
    has_valid_rvc_ckpt = bool(rvc_ckpt and Path(rvc_ckpt).is_file() and Path(rvc_ckpt).stat().st_size > 0)
    if require_rvc and not has_valid_rvc_ckpt:
        missing_msg = f"RVC 权重文件不存在或无效（{rvc_ckpt or '未指定'}），已跳过局部精修并保留直出 A（防止混入原唱音色）"
        skip_map: dict[str, str] = {}
        for d in flagged_diags:
            pid = str(d.get("phrase_id") or "")
            if pid and pid not in existing_decisions:
                skip_map[pid] = missing_msg
                d["candidate_ready"] = False
                d["needs_review"] = True
        if progress_cb:
            progress_cb("local_refine", 100.0, missing_msg, "warning")
        return {
            "candidate_manifest": {},
            "skipped_reasons": skip_map,
            "diagnostics": diagnostics,
            "phrase_traces": {},
            "attempt_history": attempt_history,
            "auto_attempts_used": budget.used,
            "cancelled": False,
            "direct_only_reason": missing_msg,
        }

    phrases_by_id = {str(p.get("id")): p for p in (score.get("phrases") or [])}
    phrase_traces: dict[str, dict[str, Any]] = {}
    routes_by_id: dict[str, dict[str, Any]] = {}
    soulx_ready = _has_soulx_backend(models_cache_dir)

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

    def _record_skip(pid: str, *, method: str, rejection_reason: str, first_fault: str = "none", reasons: list | None = None) -> None:
        hist = attempt_history.setdefault(pid, [])
        hist.append({
            "attempt_index": len(hist) + 1, "take_id": None, "method": method, "source_tag": "lead_dry",
            "input_digest": "", "elapsed_ms": 0.0, "status": "skipped", "first_fault": first_fault,
            "reasons": list(reasons or []), "rejection_reason": rejection_reason,
        })

    # Step 1: Plan primary + optional fallback routes and enforce user-decision & cap guards
    primary_groups: dict[str, list[dict[str, Any]]] = {}
    skipped_reasons: dict[str, str] = {}
    oom_blocked_pids: set[str] = set()
    soulx_needed = False

    for d in flagged_diags:
        pid = str(d.get("phrase_id") or "")
        phrase = phrases_by_id.get(pid)
        if phrase is None:
            continue

        # Q07: Never overwrite an existing user decision!
        if pid in existing_decisions:
            msg = "该句已有用户采用/保留决定，自动精修跳过且不改写用户决定"
            skipped_reasons[pid] = msg
            _record_skip(
                pid,
                method="keep_user_decision",
                rejection_reason=msg,
            )
            continue

        # Q07: Enforce persisted per-phrase and per-cover attempt caps across restarts
        prior_cnt = budget.count(pid)
        if prior_cnt >= max_per_phrase or budget.used >= max_per_cover:
            msg = f"已达到自动尝试上限（本句 {prior_cnt}/{max_per_phrase}，本任务 {budget.used}/{max_per_cover}），保留直出 A 待复核"
            skipped_reasons[pid] = msg
            d["candidate_ready"] = False
            d["needs_review"] = True
            continue

        route = plan_phrase_repair_route(phrase, d, soulx_available=soulx_ready)
        routes_by_id[pid] = route
        act = str(route["primary"])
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
                _record_skip(
                    pid,
                    method=act,
                    first_fault="lyrics",
                    reasons=list(l_check.get("reasons") or ["lyrics_unconfirmed"]),
                    rejection_reason=str(l_check["message"]),
                )
                continue
        if act == "keep_direct":
            if route.get("reason"):
                skipped_reasons[pid] = str(route["reason"])
                d["candidate_ready"] = False
            continue
        # Q06: Route ONLY dereverb-damaged phrases to pre-dereverb lead_raw (never altering full-song A)
        if str(d.get("preferred_source") or "") == "lead_raw" and lead_raw_path and Path(lead_raw_path).is_file():
            phrase["reference_vocal_override"] = lead_raw_path
            phrase["source_tag"] = "lead_raw"
            if isinstance(d.get("source_comparison"), dict):
                phrase["source_alignment"] = d["source_comparison"]
        if act == "rvc_retry":
            phrase["rvc_params_override"] = retry_params(preset)
        if act in RESING:
            soulx_needed = True
        primary_groups.setdefault(act, []).append(d)

    candidate_manifest: dict[str, dict[str, Any]] = {}
    cancelled = False

    def _run_render_subset(act_name: str, sub_items: list[dict[str, Any]], batch_dir: Path, slots: dict[str, dict]) -> None:
        pids = [str(d["phrase_id"]) for d in sub_items]
        t_start = time.perf_counter()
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
                "require_rvc": require_rvc,
                "index_rate": float(preset.get("index_rate", 0.70)),
                "protect": float(preset.get("protect", 0.33)),
                "rms_mix_rate": float(preset.get("rms_mix_rate", 0.80)),
                "models_cache_dir": models_cache_dir,
                "device": device,
                "diagnostics_trace": diagnostics_trace,
                "trace_dir": trace_dir,
            }
        )
        batch_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        per_item_ms = batch_elapsed_ms / max(1, len(sub_items))

        render_skips = res.get("skipped_reasons") or {}
        skipped_reasons.update(render_skips)
        raw_manifest = res.get("candidate_manifest") or {}
        svs_traces = res.get("phrase_traces") or {}
        svs_checks = res.get("phrase_checks") or {}

        for d in sub_items:
            pid = str(d["phrase_id"])
            phrase_snap = copy.deepcopy(phrases_by_id.get(pid) or {})
            tr = phrase_traces.get(pid)
            if tr is not None and pid in svs_traces:
                tr["checkpoints"].update((svs_traces[pid] or {}).get("checkpoints") or {})
                if (svs_traces[pid] or {}).get("candidate_check"):
                    tr["candidate_check"] = svs_traces[pid]["candidate_check"]

            cand = raw_manifest.get(pid)
            if not cand or pid in render_skips:
                d["candidate_ready"] = False
                d["needs_review"] = True
                rej_msg = str(render_skips.get(pid) or "未能生成有效候选，保留直出 A")
                skipped_reasons[pid] = rej_msg
                chk = svs_checks.get(pid) or {}
                if tr is not None:
                    if chk:
                        tr["candidate_check"] = chk
                    tr.update(localize_first_fault(tr))
                budget.finish(
                    slots[pid],
                    status="rejected",
                    elapsed_ms=round(per_item_ms, 2),
                    first_fault=str(chk.get("first_fault") or "pre_rvc_guide"),
                    reasons=list(chk.get("reasons") or ["render_skipped"]),
                    rejection_reason=rej_msg,
                )
                continue

            cand_rvc_backend = str(cand.get("rvc_backend") or "").strip().lower()
            if require_rvc and cand_rvc_backend in FORBIDDEN_RVC_BACKENDS:
                d["candidate_ready"] = False
                d["needs_review"] = True
                rej_msg = "候选未经过真实 RVC 音色转换（已阻止混入原唱/导唱音色），保留直出 A"
                skipped_reasons[pid] = rej_msg
                chk = {
                    "ok": False,
                    "status": "rejected",
                    "code": "rvc_bypassed",
                    "reasons": ["rvc_bypassed"],
                    "message": rej_msg,
                    "first_fault": "post_rvc",
                }
                if tr is not None:
                    tr["candidate_check"] = chk
                    tr.update(localize_first_fault(tr))
                budget.finish(
                    slots[pid],
                    status="rejected",
                    elapsed_ms=round(per_item_ms, 2),
                    first_fault="post_rvc",
                    reasons=["rvc_bypassed"],
                    rejection_reason=rej_msg,
                )
                continue

            p_start = float(d.get("start", cand.get("start") or 0.0))
            p_end = float(d.get("end", cand.get("end") or p_start))
            exp_dur = max(0.1, p_end - p_start)
            check_res = evaluate_candidate(
                Path(cand["wav_path"]),
                exp_dur,
                direct_a=direct_vocal_a_path,
                start=p_start,
                phrase=phrase_snap,
                action=act_name,
                automatic=True,
            )
            if check_res.get("a_needs_review"):
                d["a_needs_review"] = True
                d["a_review_reason"] = str(check_res.get("a_review_reason") or "直出 A 异常，请复核")

            local_loss = ((d.get("metrics") or {}).get("dry_to_direct_integrity") or {}).get("intervals") or []
            if check_res["ok"] and local_loss and act_name == "rvc_retry":
                # Passing a global energy/HF test alone does not prove a lost
                # syllable recovered. Compare B against the same dry reference.
                from vca_candidate import vocal_dropout_evidence
                improved = False
                evidence = {}
                try:
                    with sf.SoundFile(str(reference_vocal_path)) as src:
                        src.seek(round(p_start * src.samplerate))
                        segment = src.read(round(exp_dur * src.samplerate), dtype="float32", always_2d=True).mean(axis=1)
                        b, b_sr = sf.read(str(cand["wav_path"]), dtype="float32", always_2d=True)
                        evidence = vocal_dropout_evidence(segment, src.samplerate, b.mean(axis=1), b_sr,
                                                          start_sec=p_start, recovery_intervals=local_loss)
                        improved = (evidence["status"] == "measured" and not evidence["intervals"]
                                    and evidence["gain_db"] is not None and all(evidence["recovered"])
                                    and not check_res.get("a_needs_review"))
                except (OSError, RuntimeError, ValueError):
                    pass  # no verifiable improvement: never automatically adopt
                check_res["dry_to_candidate_integrity"] = evidence
                if not improved:
                    check_res.update(ok=False, status="rejected", code="no_improvement",
                                     reasons=["no_improvement"], first_fault="post_rvc",
                                     message="局部失声恢复证据不足，保留 A 待复核")

            # Q05: For post-RVC swallowing retries (`rvc_retry`), require genuine articulation/energy improvement over A
            if (
                check_res["ok"]
                and act_name == "rvc_retry" and not local_loss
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
                            "first_fault": "post_rvc",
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
                if tr is not None:
                    tr["take_id"] = take_id
                    tr["candidate_check"] = check_res
                    tr.update(localize_first_fault(tr))
                budget.finish(
                    slots[pid],
                    status="accepted",
                    elapsed_ms=round(per_item_ms, 2),
                    take_id=take_id,
                    first_fault="none",
                    reasons=[],
                    rejection_reason="",
                )
                # At most 1 current recommended B in candidate_manifest
                candidate_manifest[pid] = enriched
                skipped_reasons.pop(pid, None)
                d["candidate_ready"] = True
                d["needs_review"] = True
            else:
                d["candidate_ready"] = False
                d["needs_review"] = True
                rej_msg = str(check_res["message"])
                skipped_reasons[pid] = rej_msg
                if tr is not None:
                    tr["candidate_check"] = check_res
                    tr.update(localize_first_fault(tr))
                budget.finish(
                    slots[pid],
                    status="rejected",
                    elapsed_ms=round(per_item_ms, 2),
                    first_fault=str(check_res.get("first_fault") or "post_rvc"),
                    reasons=list(check_res.get("reasons") or [str(check_res.get("code") or "rejected")]),
                    rejection_reason=rej_msg,
                )

    def _dispatch(act: str, subset: list[dict[str, Any]], label: str, pct: float) -> list[dict[str, Any]]:
        """Reserve at the same boundary for batches, isolated retries and fallback."""
        nonlocal cancelled
        if _is_cancelled():
            cancelled = True
            return []

        # A phrase_id occurs once per submitted batch even if diagnostics contain duplicates.
        by_id = {str(d["phrase_id"]): d for d in subset}
        eligible = [pid for pid in by_id if budget.count(pid) < max_per_phrase]
        params = retry_params(preset) if act == "rvc_retry" else {
            "index_rate": float(preset.get("index_rate", 0.70)),
            "protect": float(preset.get("protect", 0.33)),
            "rms_mix_rate": float(preset.get("rms_mix_rate", 0.80)),
        }
        records = {}
        for pid in eligible[:max(0, max_per_cover - budget.used)]:
            phrase = phrases_by_id[pid]
            ref = str(phrase.get("reference_vocal_override") or reference_vocal_path)
            records[pid] = {
                "method": act, "source_tag": str(phrase.get("source_tag") or "lead_dry"),
                "input_digest": _compute_attempt_input_digest(phrase, method=act, ref_path=ref, params=params),
                "elapsed_ms": 0.0, "take_id": None, "first_fault": "none",
                "reasons": [], "rejection_reason": "",
            }
        batch_dir = candidates_dir / f"{label}_{uuid.uuid4().hex[:10]}"
        if records:
            batch_dir.mkdir(parents=True, exist_ok=True)
            if progress_cb:
                progress_cb("local_refine", pct, f"生成 {len(records)} 句局部候选（模式: {act}）...", "info")
            if _is_cancelled():
                cancelled = True
                return []
        slots = budget.reserve(records) if records else {}
        for pid, item in by_id.items():
            if pid not in slots:
                skipped_reasons.setdefault(
                    pid, f"已达到自动尝试上限（本句 {budget.count(pid)}/{max_per_phrase}，"
                    f"本任务 {budget.used}/{max_per_cover}），保留直出 A 待复核",
                )
                item.update(candidate_ready=False, needs_review=True)
        if not slots:
            return []

        t0 = time.perf_counter()
        try:
            _run_render_subset(act, [by_id[pid] for pid in slots], batch_dir, slots)
        except _BudgetWriteError:
            # Persistence failure is not a rendering failure; never resubmit work for it.
            raise
        except Exception as exc:
            is_oom = _is_oom_error(exc)
            if is_oom:
                try:
                    release_vram()
                except Exception:
                    pass
            fault = "oom" if is_oom else "render_error"
            msg = f"显存不足（已释放显存并保留直出 A）: {exc}" if is_oom else f"候选生成失败（保留直出 A）: {exc}"
            elapsed = round(1000.0 * (time.perf_counter() - t0) / len(slots), 2)
            retry = []
            for pid, slot in slots.items():
                # An exception while validating a later item must not re-run an already finalized item.
                if slot["status"] != "submitted":
                    continue
                item = by_id[pid]
                item.update(candidate_ready=False, needs_review=True)
                skipped_reasons[pid] = msg
                tr = phrase_traces.get(pid)
                if tr is not None:
                    tr["candidate_check"] = {"ok": False, "code": fault, "message": msg}
                    tr.update(localize_first_fault(tr))
                budget.finish(
                    slot, status="failed", elapsed_ms=elapsed, first_fault=fault,
                    reasons=[fault], rejection_reason=msg,
                )
                if is_oom:
                    oom_blocked_pids.add(pid)
                elif len(slots) > 1:
                    retry.append(item)
            return retry
        return []

    def _execute_action_groups(groups: dict[str, list[dict[str, Any]]], phase_label: str) -> None:
        nonlocal cancelled
        total_groups = max(1, len(groups))
        for g_idx, (act, items) in enumerate(groups.items()):
            if _is_cancelled():
                cancelled = True
                for rem_d in items:
                    rem_pid = str(rem_d["phrase_id"])
                    skipped_reasons.setdefault(rem_pid, "任务已取消，未启动后续尝试")
                break
            pct = 10.0 + 75.0 * (g_idx / total_groups)
            for item in _dispatch(act, items, phase_label, pct):
                if cancelled:
                    break
                _dispatch(act, [item], "iso", pct)

    # Pass 1: Primary attempts (batched by action type)
    _execute_action_groups(primary_groups, "auto")

    # Pass 2 (Q07 serial fallback): ONLY for phrases where primary failed/rejected,
    # a distinct fallback path exists, OOM/cancel did NOT occur, and attempt budget allows!
    if not cancelled:
        fallback_groups: dict[str, list[dict[str, Any]]] = {}
        for d in flagged_diags:
            pid = str(d.get("phrase_id") or "")
            if pid in candidate_manifest or pid in oom_blocked_pids or pid in existing_decisions:
                continue
            route = routes_by_id.get(pid) or {}
            fb_act = route.get("fallback")
            if not fb_act or fb_act == route.get("primary"):
                continue
            if budget.count(pid) >= max_per_phrase or budget.used >= max_per_cover:
                continue
            phrase = phrases_by_id.get(pid)
            if phrase is None:
                continue
            if fb_act in RESING:
                l_check = evaluate_lyrics(phrase)
                if not l_check["ok"]:
                    continue
                soulx_needed = True
            fallback_groups.setdefault(str(fb_act), []).append(d)

        if fallback_groups:
            _execute_action_groups(fallback_groups, "fb")

    soulx_missing_only = False
    if soulx_needed and not candidate_manifest and not _has_soulx_backend(models_cache_dir):
        if any("SoulX-Singer" in r for r in skipped_reasons.values()):
            soulx_missing_only = True

    if progress_cb:
        progress_cb(
            "local_refine",
            100.0,
            f"局部精修完成：生成 {len(candidate_manifest)} 个候选，跳过 {len(skipped_reasons)} 句（累计自动尝试 {budget.used} 次）",
            "info",
        )

    return {
        "candidate_manifest": candidate_manifest,
        "skipped_reasons": skipped_reasons,
        "diagnostics": diagnostics,
        "phrase_traces": phrase_traces,
        "attempt_history": attempt_history,
        "auto_attempts_used": budget.used,
        "cancelled": cancelled,
        "direct_only_reason": "SoulX-Singer 权重未就绪，已保留完整直出 A" if soulx_missing_only else "",
    }
