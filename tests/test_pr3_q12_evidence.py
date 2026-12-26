"""Second-review Q12 regressions. Exercise the public aggregation API and actual listener sheet."""
import csv

import pytest

from scripts.eval_m1_three_way import (
    REQUIRED_Q12_SAFETY_CHECKS,
    aggregate_q12_release_gate,
    write_anonymous_blind_sheet,
)

CLEAN = dict.fromkeys(REQUIRED_Q12_SAFETY_CHECKS, 0)
EVIDENCE = ("new_severe_dropout", "new_lyric_error", "review_time_increased")


def record(sample="S01", verdict="better_than_a", **extra):
    return {"sample_id": sample, "scenario": "fast", "split": "holdout", "verdict": verdict,
            **dict.fromkeys(EVIDENCE, False), **extra}


def summary(rows):
    return aggregate_q12_release_gate(rows, safety_checks=CLEAN)


def test_normalized_records_are_used_for_all_denominators_and_exact_replays_do_not_vote():
    good = record(timbre_id="Night")
    bad = record("S02", "  WORSE_THAN_A  ", split=" HOLDOUT ", scenario=" Fast ")
    result = summary([good, bad, record(" s01 ", " BETTER_THAN_A ", voice_id="NIGHT ", new_lyric_error=" 0 ")])
    matrix = result["release_matrix"]["fast"]
    assert result["submitted_records"] == 3 and result["total_attempted"] == 2
    assert len(result["duplicate_records"]) == 1
    assert result["duplicate_records"][0]["conflict"] is False
    assert result["outcomes"]["better_than_a"] == result["outcomes"]["worse_than_a"] == 1
    assert result["valid_denominator"] == matrix["holdout_valid_denominator"] == 2
    assert matrix["holdout_worse"] == matrix["holdout_better"] == 1
    assert matrix["decision"] == "keep_manual_only"
    assert result["failures"][0]["verdict"] == "worse_than_a"
    # An identical replay is reported, not a reason to disable a genuinely eligible scenario.
    assert summary([good, good])["release_matrix"]["fast"]["decision"] == "recommend_enable"


@pytest.mark.parametrize("difference", [{"verdict": "worse_than_a"}, {"split": "dev"}, {"new_lyric_error": True}])
def test_conflicting_replay_is_never_resolved_by_input_order(difference):
    good = record(timbre_id="Voice-1")
    conflict = {**good, **difference}
    for rows in ([good, conflict], [conflict, good]):
        result = summary(rows)
        assert result["release_matrix"]["fast"]["decision"] == "blocked_invalid_records"
        assert result["release_matrix"]["fast"]["holdout_valid_denominator"] == 0
        assert result["invalid_records"] and result["duplicate_records"][0]["conflict"] is True
        assert not result["can_merge_main"]


def test_repeated_clip_different_voices_and_models_count_independently_missing_identity_cannot_split_vote():
    results = [record(timbre_id="V1", model_id="M1"), record(voice_id="V2", model_id="M1"),
               record(timbre_id="V1", model_id="M2")]
    gate = summary(results)
    assert gate["release_matrix"]["fast"]["holdout_valid_denominator"] == 3
    assert gate["duplicate_records"] == [] and gate["can_merge_main"]
    ambiguous = summary(results + [record(timbre_id="V1")])
    assert ambiguous["release_matrix"]["fast"]["decision"] == "blocked_invalid_records"
    assert not ambiguous["can_merge_main"]


@pytest.mark.parametrize("field", EVIDENCE)
@pytest.mark.parametrize("value", [None, "", "unknown", 2, [], "not measured"])
def test_missing_or_unparseable_evidence_never_becomes_confirmed_clean(field, value):
    good = record()
    if value is None:
        del good[field]
    else:
        good[field] = value
    result = summary([good, record("S02")])
    assert result["release_matrix"]["fast"]["decision"] == "blocked_insufficient_evidence"
    assert not result["can_merge_main"]
    assert result["incomplete_evidence"][0]["missing_or_invalid_fields"] == [field]
    out = dict(zip(EVIDENCE, ("severe_dropout_detected", "new_lyric_error_detected", "review_time_increased")))
    assert result["release_matrix"]["fast"][out[field]] is None


@pytest.mark.parametrize("field", EVIDENCE)
def test_explicit_csv_false_and_positive_observation(field):
    row = record(new_severe_dropout="  FALSE ", new_lyric_error=0, review_time_increased="0")
    assert summary([row])["release_matrix"]["fast"]["decision"] == "recommend_enable"
    row[field] = " TrUe "
    assert summary([row])["release_matrix"]["fast"]["decision"] == "keep_manual_only"


def test_blind_sheet_collects_per_track_observations_without_attributing_the_method(tmp_path):
    paths = write_anonymous_blind_sheet(blind_dir=tmp_path, sample_label="s", blind_map={
        "A": {"variant": "private_variant", "blind_wav": "s_A.wav", "duration_sec": 2},
    })
    with open(paths["csv"], encoding="utf-8-sig", newline="") as handle:
        [row] = csv.DictReader(handle)
    assert None not in row
    for field in ("lyric_errors", "severe_dropout_observed", "review_time_sec"):
        assert row[field] == ""
    assert "private_variant" not in str(row)


@pytest.mark.parametrize("verdict", ["unrateable", "not_generated", "fallback_to_a"])
@pytest.mark.parametrize("field", EVIDENCE)
def test_nonrateable_unknown_evidence_cannot_disappear_from_holdout(verdict, field):
    unknown = record("S02", verdict)
    del unknown[field]
    gate = summary([record(), unknown])
    matrix = gate["release_matrix"]["fast"]
    assert matrix["total_records"] == 2
    assert matrix["holdout_valid_denominator"] == 1
    assert gate["outcomes"][verdict] == 1
    assert gate["failures"][0]["verdict"] == verdict
    assert gate["incomplete_evidence"][0]["missing_or_invalid_fields"] == [field]
    assert matrix["decision"] == "blocked_insufficient_evidence"
    assert not gate["can_merge_main"]
    # Known negative evidence can justify keeping the feature manual-only.
    unknown["new_severe_dropout"] = True
    assert summary([record(), unknown])["release_matrix"]["fast"]["decision"] == "keep_manual_only"


def test_non_holdout_unknown_observations_do_not_pollute_holdout_evidence():
    training = {"sample_id": "train", "scenario": "fast", "split": "train", "verdict": "unrateable"}
    gate = summary([record(), training])
    assert gate["release_matrix"]["fast"]["holdout_valid_denominator"] == 1
    assert gate["release_matrix"]["fast"]["decision"] == "recommend_enable"
    assert gate["incomplete_evidence"] == []
