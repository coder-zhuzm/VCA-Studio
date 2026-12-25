"""V3.1 Q04 regression tests: lyrics & phoneme preservation, capacity preflight, and safe degradation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from app.services.score_reflow import (
    lyrics_to_pinyins,
    preflight_lyric_reflow,
    reflow_phrase_notes,
    reflow_score_phrase,
)
from vca_candidate import evaluate_lyrics, lyric_error
from worker.pipelines.phrase_diagnostics import diagnose_cover_phrases
from worker.pipelines.soulx_bridge import (
    build_soulx_segment_meta,
    mandarin_chars_to_soulx_phones,
    validate_phrase_phonemes,
)
from worker.pipelines.svs_render import compute_phrase_cache_key
from worker.pipelines.transcribe_score import (
    align_lrc_timestamps_to_notes,
    align_lyrics_to_notes,
    merge_confirmed_lyrics_into_phrases,
    run_transcribe_score_pipeline,
)

SR = 16000


def _sample_notes() -> list[dict]:
    return [
        {"start": 0.5, "end": 1.0, "midi": 60},
        {"start": 1.0, "end": 1.5, "midi": 62},
    ]


def _sine_wav(path: Path, freq: float = 330.0, dur: float = 2.0, sr: int = SR) -> Path:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    wav = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path


def test_q04_missing_asr_real_lala_legacy_placeholder_and_unconfirmed_asr() -> None:
    """Q04: missing ASR, real '啦啦', legacy unmarked placeholder, and unconfirmed ASR degradation."""
    # 1. Missing ASR
    missing_phr = align_lyrics_to_notes(_sample_notes(), "")[0]
    assert missing_phr["lyrics_source"] == "missing"
    assert missing_phr["lyrics_confirmed"] is False
    ev_missing = evaluate_lyrics(missing_phr)
    assert not ev_missing["ok"]
    assert ev_missing["code"] == "lyrics_unconfirmed"
    assert ev_missing["recommended_fallback"] in ("keep_direct", "rvc_retry")

    # 2. Real "啦啦" explicitly provided or confirmed passes
    real_lala = align_lyrics_to_notes(_sample_notes(), "啦啦")[0]
    assert real_lala["lyrics_source"] == "provided"
    assert real_lala["lyrics_confirmed"] is True
    assert evaluate_lyrics(real_lala)["ok"] is True
    assert lyric_error(real_lala) == ""

    # 3. Legacy unmarked "啦啦" placeholder is rejected
    legacy_lala = dict(real_lala)
    legacy_lala.pop("lyrics_source", None)
    legacy_lala.pop("lyrics_confirmed", None)
    ev_legacy = evaluate_lyrics(legacy_lala)
    assert not ev_legacy["ok"]
    assert ev_legacy["code"] == "lyrics_unconfirmed"

    # 4. Unconfirmed ASR phrase degrades to keep_direct / rvc_retry instead of Mandarin SVS
    asr_phr = align_lyrics_to_notes(_sample_notes(), "测试")[0]
    asr_phr["lyrics_source"] = "asr"
    asr_phr["lyrics_confirmed"] = False
    ev_asr = evaluate_lyrics(asr_phr)
    assert not ev_asr["ok"]
    assert ev_asr["code"] == "lyrics_unconfirmed"
    assert ev_asr["recommended_fallback"] in ("keep_direct", "rvc_retry")


def test_q04_confirmed_manual_input_overrides_asr_on_rerun(tmp_path: Path) -> None:
    """Q04: confirmed manual lyrics always take precedence over automatic ASR."""
    fresh_asr = align_lyrics_to_notes(_sample_notes(), "误识")[0]
    fresh_asr["lyrics_source"] = "asr"
    fresh_asr["lyrics_confirmed"] = False

    confirmed = align_lyrics_to_notes(_sample_notes(), "真词")[0]
    confirmed["lyrics_source"] = "confirmed"
    confirmed["lyrics_confirmed"] = True
    confirmed["lyrics_revision"] = 3

    merged = merge_confirmed_lyrics_into_phrases([fresh_asr], [confirmed])
    assert len(merged) == 1
    assert merged[0]["new_lyrics"] == "真词"
    assert merged[0]["lyrics_source"] == "confirmed"
    assert merged[0]["lyrics_confirmed"] is True
    assert merged[0]["lyrics_revision"] == 3


def test_q04_single_char_polyphones_preserved_end_to_end() -> None:
    """Q04: single-char polyphones (长大/长夜, 音乐/快乐, explicit note pinyin override) preserved."""
    valid_phones = {
        "<SP>", "<UNK>",
        "zh_zhang3", "zh_da4", "zh_chang2", "zh_ye4",
        "zh_yin1", "zh_yue4", "zh_kuai4", "zh_le4",
        "zh_shan4", "zh_dan1",
    }

    # Singing polyphone dictionary applies in transcribe_score aligners too
    notes4 = [
        {"start": 0.0, "end": 0.3, "midi": 60},
        {"start": 0.3, "end": 0.6, "midi": 62},
        {"start": 0.6, "end": 0.9, "midi": 64},
        {"start": 0.9, "end": 1.2, "midi": 65},
    ]
    phr = align_lyrics_to_notes(notes4, "长大长夜")[0]
    assert [n["pinyin"] for n in phr["notes"]] == ["zhang", "da", "chang", "ye"]
    assert all(n.get("tone") in (1, 2, 3, 4, 5) for n in phr["notes"])

    built = build_soulx_segment_meta(phr, valid_phones)
    assert built is not None
    meta, _ = built
    assert "zh_zhang3" in meta["phoneme"]
    assert "zh_chang2" in meta["phoneme"]

    # Explicit single-character polyphone override on a note (e.g. 单 -> shan4)
    single_override_phr = {
        "id": "phr_poly",
        "start": 0.0,
        "end": 0.8,
        "orig_lyrics": "单",
        "new_lyrics": "单",
        "lyrics_source": "confirmed",
        "lyrics_confirmed": True,
        "notes": [
            {"id": "n1", "start": 0.0, "end": 0.8, "midi": 64, "char": "单", "pinyin": "shan", "tone": 4, "type": "lyric"},
        ],
    }
    phones = mandarin_chars_to_soulx_phones(
        ["单"], valid_phones, note_pinyins=["shan"], note_tones=[4]
    )
    assert phones == ["zh_shan4"]
    v = validate_phrase_phonemes(single_override_phr, valid_phones)
    assert v["ok"] is True
    assert v["phones"] == ["zh_shan4"]


def test_q04_fast_rap_add_chars_preflight_and_no_cross_phrase_overflow(tmp_path: Path) -> None:
    """Q04: preflight capacity check warns & returns adjustable range; timeline never crosses next phrase."""
    p1 = {
        "id": "phr_001",
        "start": 0.0,
        "end": 0.6,
        "orig_lyrics": "你好",
        "new_lyrics": "你好",
        "lyrics_source": "confirmed",
        "lyrics_confirmed": True,
        "notes": [
            {"id": "p1_n1", "start": 0.0, "end": 0.3, "midi": 60, "char": "你", "pinyin": "ni", "type": "lyric"},
            {"id": "p1_n2", "start": 0.3, "end": 0.6, "midi": 62, "char": "好", "pinyin": "hao", "type": "lyric"},
        ],
    }
    p2 = {
        "id": "phr_002",
        "start": 0.65,
        "end": 1.4,
        "orig_lyrics": "世界",
        "new_lyrics": "世界",
        "lyrics_source": "confirmed",
        "lyrics_confirmed": True,
        "notes": [
            {"id": "p2_n1", "start": 0.65, "end": 1.0, "midi": 64, "char": "世", "pinyin": "shi", "type": "lyric"},
            {"id": "p2_n2", "start": 1.0, "end": 1.4, "midi": 65, "char": "界", "pinyin": "jie", "type": "lyric"},
        ],
    }

    # Preflight: 12 chars into 0.6s phrase -> cannot fit (max capacity 4)
    pf = preflight_lyric_reflow(p1, "一二三四五六七八九十甲乙", next_phrase_start=p2["start"])
    assert pf["ok"] is False
    assert pf["requested_chars"] == 12
    assert pf["max_capacity"] == 4
    assert pf["overflow_chars"] == 8
    assert pf["warning"]
    assert pf["adjustable_range"]["start"] == 0.0
    assert pf["adjustable_range"]["max_end"] <= p2["start"]
    assert pf["adjustable_range"]["min_required_duration"] > pf["adjustable_range"]["current_duration"]

    # Reflow with 4 chars fits cleanly and NEVER crosses next phrase start
    updated_score, _ = reflow_score_phrase({"phrases": [p1, p2]}, "phr_001", "一二三四")
    reflowed_p1 = updated_score["phrases"][0]
    assert reflowed_p1["end"] <= p2["start"]
    assert all(n["end"] <= p2["start"] for n in reflowed_p1["notes"])
    assert reflowed_p1["lyrics_revision"] == 1

    # LRC alignment with rapid characters also NEVER crosses next LRC line start
    lrc_lines = [
        {"start": 0.0, "end": 0.5, "text": "快嘴连珠十个字一二三"},
        {"start": 0.55, "end": 1.5, "text": "下一句"},
    ]
    lrc_phrases = align_lrc_timestamps_to_notes(
        [{"start": 0.05, "end": 0.45, "midi": 60}, {"start": 0.6, "end": 1.4, "midi": 64}],
        lrc_lines,
    )
    assert len(lrc_phrases) == 2
    assert lrc_phrases[0]["end"] <= lrc_phrases[1]["start"] + 1e-6
    assert all(n["end"] <= lrc_phrases[1]["start"] + 1e-6 for n in lrc_phrases[0]["notes"])

    # API preflight rejects overflow cleanly with 422 and warning + adjustable range before touching score
    wav = _sine_wav(tmp_path / "a.wav")

    def runner(stage: str, cov: dict, _cb) -> dict:
        return {
            "prepare": {"output_path": str(wav), "artifacts": {"lead_dry": str(wav)}},
            "base_convert": {"output_path": str(wav), "artifacts": {"direct_vocal_a": str(wav)}},
            "phrase_check": {"project_score": {"phrases": [p1, p2]}, "diagnostics": [
                {"phrase_id": "phr_001", "start": 0.0, "end": 0.6, "lyrics": "你好", "flagged": True},
            ]},
        }.get(stage, {})

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    with TestClient(app) as client:
        rec = client.post("/api/v3/covers", json={"source_audio_path": str(wav), "auto_refine": True}).json()
        cid = rec["cover"]["id"]
        assert app.state.v3_orchestrator.wait_until_idle(timeout=5)
        r_pf = client.post(
            f"/api/v3/covers/{cid}/lyrics_preflight",
            json={"phrase_id": "phr_001", "new_lyrics": "一二三四五六七八九十甲乙"},
        )
        assert r_pf.status_code == 200
        body = r_pf.json()
        assert body["ok"] is False
        assert body["overflow_chars"] == 8
        assert body["adjustable_range"]["max_end"] <= p2["start"]

        r_resing = client.post(
            f"/api/v3/covers/{cid}/resing_phrase",
            json={"phrase_id": "phr_001", "action": "resing_midi", "new_lyrics": "一二三四五六七八九十甲乙"},
        )
        assert r_resing.status_code == 422
        assert "改词未完成" in r_resing.text


def test_q04_mixed_language_unknown_phonemes_and_cantonese_asr_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Q04: mixed language & unknown phonemes rejected; Chinese ASR never auto-verified as Cantonese/Min-Nan."""
    # 1. Mixed language rejected for Mandarin SVS
    mixed_phr = align_lyrics_to_notes(_sample_notes(), "Hello世界")[0]
    assert mixed_phr["lyrics_language"] == "mixed"
    ev_mixed = evaluate_lyrics(mixed_phr)
    assert not ev_mixed["ok"]
    assert ev_mixed["code"] == "phoneme_unsupported"

    # 2. Unknown phoneme in SoulX phone_set rejected with structured issue
    valid_phones = {"<SP>", "<UNK>", "zh_ce4"}
    unk_phr = align_lyrics_to_notes(_sample_notes(), "测试")[0]
    v_unk = validate_phrase_phonemes(unk_phr, valid_phones)
    assert v_unk["ok"] is False
    assert v_unk["code"] == "phoneme_unsupported"
    assert any(iss["code"] == "phoneme_unsupported" and iss["char"] == "试" for iss in v_unk["issues"])
    assert build_soulx_segment_meta(unk_phr, valid_phones) is None

    # 3. Overly short note duration (< 0.06s) flagged by per-char check
    short_phr = {
        "id": "phr_short",
        "start": 0.0,
        "end": 0.04,
        "orig_lyrics": "测",
        "new_lyrics": "测",
        "lyrics_source": "confirmed",
        "lyrics_confirmed": True,
        "notes": [{"id": "n1", "start": 0.0, "end": 0.04, "midi": 60, "char": "测", "pinyin": "ce", "tone": 4, "type": "lyric"}],
    }
    ev_short = evaluate_lyrics(short_phr)
    assert not ev_short["ok"]
    assert "note_too_short" in ev_short["reasons"]

    # 4. Chinese ASR result MUST NOT be auto-marked as Cantonese (yue) or Min-Nan (nan) pronunciation_verified
    wav = _sine_wav(tmp_path / "yue.wav")
    monkeypatch.setattr("worker.pipelines.transcribe_score._run_chinese_asr", lambda *a, **kw: "[00:00.10] 海阔天空")
    for dialect in ("yue", "nan"):
        res = run_transcribe_score_pipeline(
            {
                "vocal_path": str(wav),
                "lyrics_text": "",
                "lyrics_language": dialect,
                "output_score_path": str(tmp_path / f"score_{dialect}.json"),
            }
        )
        p0 = res["score"]["phrases"][0]
        assert p0["lyrics_source"] == "asr"
        assert p0["lyrics_language"] == dialect
        assert p0["pronunciation_verified"] is False
        assert p0["lyrics_confirmed"] is False
        ev_d = evaluate_lyrics(p0)
        assert not ev_d["ok"]
        assert ev_d["recommended_fallback"] in ("keep_direct", "rvc_retry")


def test_q04_spectral_only_anomaly_never_claims_confirmed_missing_words(tmp_path: Path) -> None:
    """Q04: spectral/RMS anomalies must never display '确定漏词'."""
    sr = 48000
    t = np.linspace(0.0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)
    src = 0.25 * np.sin(2.0 * np.pi * 300.0 * t) + 0.18 * np.sin(2.0 * np.pi * 4200.0 * t)
    direct = 0.25 * np.sin(2.0 * np.pi * 300.0 * t)  # HF drop only
    src_p = tmp_path / "src.wav"
    dir_p = tmp_path / "dir.wav"
    sf.write(str(src_p), src, sr, subtype="PCM_16")
    sf.write(str(dir_p), direct, sr, subtype="PCM_16")

    score = {
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [300.0] * 120},
        "phrases": [
            {
                "id": "phr_spec",
                "start": 0.0,
                "end": 1.2,
                "orig_lyrics": "高频衰减",
                "new_lyrics": "高频衰减",
                "lyrics_source": "asr",
                "lyrics_confirmed": False,
                "notes": [
                    {"start": i * 0.3, "end": (i + 1) * 0.3, "midi": 62, "char": ch, "type": "lyric"}
                    for i, ch in enumerate("高频衰减")
                ],
            }
        ],
    }
    diags = diagnose_cover_phrases(score=score, source_vocal_path=str(src_p), direct_vocal_path=str(dir_p))
    assert len(diags) == 1
    assert "确定漏词" not in diags[0]["reason"]
    assert diags[0]["suggested_action"] in ("rvc_retry", "keep_direct")


def test_q04_manual_correction_invalidates_only_edited_phrase_cache() -> None:
    """Q04: manually editing phrase 1 invalidates ONLY phrase 1's cache key; phrase 2 stays identical."""
    p1 = align_lyrics_to_notes(
        [{"start": 0.0, "end": 0.5, "midi": 60}, {"start": 0.5, "end": 1.0, "midi": 62}],
        "原词",
    )[0]
    p1["id"] = "phr_001"
    p2 = align_lyrics_to_notes(
        [{"start": 1.5, "end": 2.0, "midi": 64}, {"start": 2.0, "end": 2.5, "midi": 65}],
        "不动",
    )[0]
    p2["id"] = "phr_002"

    params = {"index_rate": 0.7, "protect": 0.33, "rms_mix_rate": 0.8}
    k1_before = compute_phrase_cache_key(p1, model_id="m1", transpose_vocal_semitones=0, params=params, guide_ver="v4")
    k2_before = compute_phrase_cache_key(p2, model_id="m1", transpose_vocal_semitones=0, params=params, guide_ver="v4")

    # Manually edit ONLY phrase 1 (or confirm same text with revision bump)
    score_after, _ = reflow_score_phrase({"phrases": [p1, p2]}, "phr_001", "新词")
    p1_after, p2_after = score_after["phrases"]
    k1_after = compute_phrase_cache_key(p1_after, model_id="m1", transpose_vocal_semitones=0, params=params, guide_ver="v4")
    k2_after = compute_phrase_cache_key(p2_after, model_id="m1", transpose_vocal_semitones=0, params=params, guide_ver="v4")

    assert k1_after != k1_before
    assert k2_after == k2_before
