"""Charge submitted phrase work even if a batch, post-processing, or worker fails."""

from __future__ import annotations

from pathlib import Path

import pytest

from worker.pipelines import auto_refine


def _payload(tmp_path: Path, used: int, per_phrase: int = 2) -> dict:
    ids = ("one", "two")
    return {
        "score": {"phrases": [{"id": pid, "start": i, "end": i + 1} for i, pid in enumerate(ids)]},
        "diagnostics": [
            {"phrase_id": pid, "flagged": True, "issue_type": "inter_phrase_noise", "suggested_action": "clean_local"}
            for pid in ids
        ],
        "require_rvc": False,
        "candidates_dir": str(tmp_path / "cover-a" / "candidates"),
        "prior_attempts_used": used,
        "max_auto_attempts_per_phrase": per_phrase,
    }


@pytest.mark.parametrize(
    ("already_used", "per_phrase", "expected"),
    [
        (10, 2, [["one", "two"]]),                     # whole remaining budget consumed by failed batch
        (9, 2, [["one", "two"], ["one"]]),             # one isolation attempt still affordable
        (8, 2, [["one", "two"], ["one"], ["two"]]),    # both isolation attempts still affordable
        (0, 1, [["one", "two"]]),                      # each phrase already spent its only slot
    ],
)
def test_failed_dispatches_cost_one_slot_per_submitted_phrase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, already_used: int, per_phrase: int, expected: list[list[str]]
) -> None:
    calls = []

    def fail(payload):
        calls.append(payload["phrase_ids"])
        raise RuntimeError("render stopped")

    monkeypatch.setattr(auto_refine, "run_svs_render_pipeline", fail)
    payload = _payload(tmp_path, already_used, per_phrase)
    result = auto_refine.run_v3_local_refine_pipeline(payload)
    assert calls == expected
    submitted = [pid for batch in calls for pid in batch]
    assert result["auto_attempts_used"] == already_used + len(submitted) <= 12
    for pid in ("one", "two"):
        history = result["attempt_history"][pid]
        assert len(history) == submitted.count(pid)
        assert all(r["status"] == "failed" and r["input_digest"] and "render stopped" in r["rejection_reason"] for r in history)
    assert result["candidate_manifest"] == {}

    # Normal orchestrator restart: reloading both stopped-run history and local
    # reservations must not count them twice or manufacture extra attempts.
    resumed = auto_refine.run_v3_local_refine_pipeline({
        **payload, "prior_attempt_history": result["attempt_history"], "prior_attempts_used": result["auto_attempts_used"]
    })
    assert calls == expected
    assert resumed["attempt_history"] == result["attempt_history"]
    assert resumed["auto_attempts_used"] == result["auto_attempts_used"]


def test_worker_loss_after_dispatch_keeps_reservations_without_a_returned_result(tmp_path, monkeypatch):
    calls = []

    def interrupted(payload):
        calls.append(payload["phrase_ids"])
        raise KeyboardInterrupt  # no pipeline return; orchestrator has only its old counters

    monkeypatch.setattr(auto_refine, "run_svs_render_pipeline", interrupted)
    payload = _payload(tmp_path, 10)
    with pytest.raises(KeyboardInterrupt):
        auto_refine.run_v3_local_refine_pipeline(payload)
    assert calls == [["one", "two"]]

    resumed = auto_refine.run_v3_local_refine_pipeline(payload)
    assert calls == [["one", "two"]]
    assert resumed["auto_attempts_used"] == 12
    assert [resumed["attempt_history"][pid][0]["status"] for pid in calls[0]] == ["submitted", "submitted"]


def test_partial_result_failure_only_retries_unfinished_phrase(tmp_path, monkeypatch):
    calls = []

    def malformed_second_result(payload):
        pids = payload["phrase_ids"]
        calls.append(pids)
        if len(pids) == 2:
            # First phrase is fully assessed; the second lacks a required path.
            return {"skipped_reasons": {"one": "not improved"}, "candidate_manifest": {"two": {"action": "clean_local"}}}
        return {"skipped_reasons": {"two": "no candidate"}}

    monkeypatch.setattr(auto_refine, "run_svs_render_pipeline", malformed_second_result)
    result = auto_refine.run_v3_local_refine_pipeline(_payload(tmp_path, 9))
    assert calls == [["one", "two"], ["two"]]
    assert result["auto_attempts_used"] == 12
    assert [r["status"] for r in result["attempt_history"]["one"]] == ["rejected"]
    assert [r["status"] for r in result["attempt_history"]["two"]] == ["failed", "rejected"]


def test_cancellation_before_submit_costs_nothing_and_after_failed_batch_stops_retries(tmp_path, monkeypatch):
    calls = []

    def cancel_after_batch(payload):
        calls.append(payload["phrase_ids"])
        raise RuntimeError("failed batch")

    monkeypatch.setattr(auto_refine, "run_svs_render_pipeline", cancel_after_batch)
    payload = _payload(tmp_path, 0)
    before = auto_refine.run_v3_local_refine_pipeline({**payload, "cancel_check": lambda: True})
    assert before["cancelled"] and before["auto_attempts_used"] == 0 and not calls

    after = auto_refine.run_v3_local_refine_pipeline({**payload, "cancel_check": lambda: bool(calls)})
    assert calls == [["one", "two"]]
    assert after["cancelled"] and after["auto_attempts_used"] == 2
    assert all(rows[0]["status"] == "failed" for rows in after["attempt_history"].values())


def test_two_workers_cannot_claim_the_same_last_cover_slot(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    calls = []
    ready = Barrier(2)
    payload = _payload(tmp_path, 11)

    def before_submit(stage, pct, message, level):
        if pct < 100:
            ready.wait(timeout=10)

    def render(request):
        calls.append(request["phrase_ids"])
        return {"skipped_reasons": {pid: "no candidate" for pid in request["phrase_ids"]}}

    monkeypatch.setattr(auto_refine, "run_svs_render_pipeline", render)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(auto_refine.run_v3_local_refine_pipeline, payload, before_submit) for _ in range(2)]
        results = [f.result(timeout=15) for f in futures]

    assert calls == [["one"]]
    assert [r["auto_attempts_used"] for r in results] == [12, 12]
    resumed = auto_refine.run_v3_local_refine_pipeline(payload)
    assert len(resumed["attempt_history"]["one"]) == 1
    assert resumed["attempt_history"]["one"][0]["status"] == "rejected"
