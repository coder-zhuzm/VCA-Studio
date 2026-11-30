"""Phase 2 regression tests: SOFA word_spans -> SOME notes alignment (B-07),
hybrid original vocal preservation (B-06), shared singing polyphones (B-08),
and real silero-vad availability (B-11).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.services.score_reflow import reflow_phrase_notes
from worker.pipelines.soulx_bridge import build_soulx_segment_meta, mandarin_chars_to_soulx_phones
from worker.pipelines.svs_render import run_svs_render_pipeline
from worker.pipelines.transcribe_score import align_word_spans_to_notes


def test_b07_sofa_word_spans_to_some_notes_alignment() -> None:
    # 2 phrases separated by 1.2s pause:
    # - Phrase 1: "原" spans 2 notes (multi-note slur!), "来" spans 1 note
    # - Phrase 2: "你好" shares 1 sustained SOME note -> split cleanly at exact SOFA word boundary
    some_notes = [
        {"start": 0.10, "end": 0.40, "midi": 64},
        {"start": 0.40, "end": 0.70, "midi": 66},
        {"start": 0.72, "end": 1.10, "midi": 67},
        {"start": 2.30, "end": 3.10, "midi": 69},
    ]
    word_spans = [
        (0.10, 0.70, "yuan"),
        (0.72, 1.10, "lai"),
        (2.30, 2.70, "ni"),
        (2.70, 3.10, "hao"),
    ]
    chars = ["原", "来", "你", "好"]

    phrases = align_word_spans_to_notes(some_notes, word_spans, chars, phrase_gap_sec=0.65)
    assert len(phrases) == 2

    # Phrase 1: "原" gets note 0 as lyric and note 1 as slur ("-")
    p1_notes = phrases[0]["notes"]
    assert [(n["char"], n["type"], n["midi"]) for n in p1_notes] == [
        ("原", "lyric", 64),
        ("-", "slur", 66),
        ("来", "lyric", 67),
    ]
    assert phrases[0]["lyric_modified"] is False
    assert phrases[0]["pitch_modified"] is False

    # Phrase 2: sustained note [2.30, 3.10] split at 2.70 into "你" and "好"
    p2_notes = phrases[1]["notes"]
    assert [(n["char"], n["start"], n["end"], n["midi"]) for n in p2_notes] == [
        ("你", 2.3, 2.7, 69),
        ("好", 2.7, 3.1, 69),
    ]


def test_b08_shared_singing_polyphone_consistency() -> None:
    valid_phones = {
        "zh_zhang3",
        "zh_chang2",
        "zh_da4",
        "zh_ye4",
        "zh_yin1",
        "zh_yue4",
        "zh_le4",
        "zh_kuai4",
        "zh_jue2",
        "zh_jiang4",
        "zh_qiang2",
        "<SP>",
        "<UNK>",
    }

    # Direct polyphone resolution in soulx_bridge
    p_grow = mandarin_chars_to_soulx_phones(["长", "大"], valid_phones)
    p_night = mandarin_chars_to_soulx_phones(["长", "夜"], valid_phones)
    assert p_grow == ["zh_zhang3", "zh_da4"]
    assert p_night == ["zh_chang2", "zh_ye4"]

    # End-to-end consistency: score_reflow -> build_soulx_segment_meta
    base_phrase = {
        "id": "phr_001",
        "index": 0,
        "start": 0.0,
        "end": 1.6,
        "orig_lyrics": "旧词测试",
        "new_lyrics": "旧词测试",
        "notes": [
            {"id": "n1", "start": 0.0, "end": 0.4, "midi": 60, "char": "旧", "pinyin": "jiu", "type": "lyric"},
            {"id": "n2", "start": 0.4, "end": 0.8, "midi": 62, "char": "词", "pinyin": "ci", "type": "lyric"},
            {"id": "n3", "start": 0.8, "end": 1.2, "midi": 64, "char": "测", "pinyin": "ce", "type": "lyric"},
            {"id": "n4", "start": 1.2, "end": 1.6, "midi": 65, "char": "试", "pinyin": "shi", "type": "lyric"},
        ],
    }
    reflowed, _ = reflow_phrase_notes(base_phrase, "长大音乐")
    assert reflowed["lyric_modified"] is True
    assert [n["pinyin"] for n in reflowed["notes"]] == ["zhang", "da", "yin", "yue"]

    seg = build_soulx_segment_meta(reflowed, valid_phones)
    assert seg is not None
    meta, _ = seg
    voiced_phones = [p for p in meta["phoneme"].split() if p != "<SP>"]
    assert voiced_phones == ["zh_zhang3", "zh_da4", "zh_yin1", "zh_yue4"]


def test_b06_hybrid_original_vocal_preservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    sr = 48000
    t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    ref_wav = (0.3 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    ref_path = tmp_path / "lead_dry.wav"
    sf.write(str(ref_path), ref_wav, sr, subtype="PCM_16")

    score = {
        "version": 1,
        "bpm": 120.0,
        "detected_key": {"root": "C", "mode": "major", "scale_pitch_classes": [0, 2, 4, 5, 7, 9, 11]},
        "transpose_vocal_semitones": 0,
        "transpose_inst_semitones": 0,
        "phrases": [
            {
                "id": "phr_001",
                "index": 0,
                "start": 0.0,
                "end": 1.0,
                "orig_lyrics": "原唱未改",
                "new_lyrics": "原唱未改",
                "lyric_modified": False,
                "pitch_modified": False,
                "dirty": True,
                "rendered_wav": "",
                "notes": [
                    {"id": "p1_n1", "start": 0.0, "end": 0.5, "midi": 64, "char": "原", "pinyin": "yuan", "type": "lyric"},
                    {"id": "p1_n2", "start": 0.5, "end": 1.0, "midi": 64, "char": "唱", "pinyin": "chang", "type": "lyric"},
                ],
            },
            {
                "id": "phr_002",
                "index": 1,
                "start": 1.5,
                "end": 2.5,
                "orig_lyrics": "原词",
                "new_lyrics": "新词",
                "lyric_modified": True,
                "pitch_modified": False,
                "dirty": True,
                "rendered_wav": "",
                "notes": [
                    {"id": "p2_n1", "start": 1.5, "end": 2.0, "midi": 67, "char": "新", "pinyin": "xin", "type": "lyric"},
                    {"id": "p2_n2", "start": 2.0, "end": 2.5, "midi": 69, "char": "词", "pinyin": "ci", "type": "lyric"},
                ],
            },
        ],
    }

    res = run_svs_render_pipeline(
        {
            "score": score,
            "cache_dir": str(tmp_path / "caches"),
            "output_vocal_path": str(tmp_path / "rendered_lead_vocal.wav"),
            "reference_vocal_path": str(ref_path),
            "models_cache_dir": str(tmp_path / "empty_cache"),
            "device": "cpu",
        }
    )
    assert "orig_lead_dry_hybrid" in res["svs_backends"]
    assert res["rendered_phrases"] == 2
    assert Path(res["output_vocal_path"]).is_file()

    # Phrase 1 cache should match the original 330Hz reference audio closely in its interior
    p1_wav, _ = sf.read(res["score"]["phrases"][0]["rendered_wav"], dtype="float32")
    interior_diff = float(np.max(np.abs(p1_wav[4800:43200] - ref_wav[4800:43200])))
    assert interior_diff < 1e-3


def test_b11_silero_vad_installed() -> None:
    import silero_vad

    assert hasattr(silero_vad, "load_silero_vad")
    assert hasattr(silero_vad, "get_speech_timestamps")
