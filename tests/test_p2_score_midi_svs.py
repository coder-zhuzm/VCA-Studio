"""P2 automated tests: score reflow, UTF-8 Chinese MIDI round-trip, transcription, and SHA1 phrase caching."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import soundfile as sf

from app.services.midi_io import export_score_to_midi, import_midi_to_score
from app.services.score_reflow import (
    MIN_SPLIT_DURATION,
    lyrics_to_pinyins,
    reflow_phrase_notes,
    snap_midi_to_scale,
)
from worker.pipelines.svs_render import run_svs_render_pipeline
from worker.pipelines.transcribe_score import detect_key_krumhansl, run_transcribe_score_pipeline


def _sample_phrase() -> dict:
    return {
        "id": "phr_001",
        "index": 0,
        "start": 1.0,
        "end": 3.4,
        "orig_lyrics": "原来是你",
        "new_lyrics": "原来是你",
        "dirty": False,
        "rendered_wav": "",
        "notes": [
            {"id": "n1", "start": 1.0, "end": 1.5, "midi": 60, "char": "原", "pinyin": "yuan", "type": "lyric"},
            {"id": "n2", "start": 1.5, "end": 2.0, "midi": 62, "char": "来", "pinyin": "lai", "type": "lyric"},
            {"id": "n3", "start": 2.0, "end": 2.4, "midi": 64, "char": "-", "pinyin": "-", "type": "slur"},
            {"id": "n4", "start": 2.4, "end": 2.9, "midi": 64, "char": "是", "pinyin": "shi", "type": "lyric"},
            {"id": "n5", "start": 2.9, "end": 3.4, "midi": 67, "char": "你", "pinyin": "ni", "type": "lyric"},
        ],
    }


def test_score_reflow_same_add_remove_and_polyphones() -> None:
    # Polyphone singing dictionary check
    py1, _ = lyrics_to_pinyins(list("长大长夜"))
    assert py1 == ["zhang", "da", "chang", "ye"]
    py2, _ = lyrics_to_pinyins(list("音乐快乐"))
    assert py2 == ["yin", "yue", "kuai", "le"]

    # 1. Equal length (K == 4): keeps slur position intact
    phr_same, _ = reflow_phrase_notes(_sample_phrase(), "守护风景")
    assert phr_same["dirty"] is True
    assert [n["char"] for n in phr_same["notes"]] == ["守", "护", "-", "风", "景"]
    assert phr_same["notes"][2]["type"] == "slur"

    # 2. Add chars (K == 7 > 4): promotes slur first, then splits longest notes >= 0.12s
    phr_add, _ = reflow_phrase_notes(_sample_phrase(), "原来你是我最爱")
    lyric_chars = [n["char"] for n in phr_add["notes"] if n["type"] == "lyric"]
    assert "".join(lyric_chars) == "原来你是我最爱"
    assert len(lyric_chars) == 7
    for n in phr_add["notes"]:
        assert (n["end"] - n["start"]) >= MIN_SPLIT_DURATION - 1e-4

    # 3. Remove chars (K == 2 < 4): reduces lyric notes to 2 via merge/slur
    phr_rem, _ = reflow_phrase_notes(_sample_phrase(), "再见")
    rem_lyrics = [n["char"] for n in phr_rem["notes"] if n["type"] == "lyric"]
    assert "".join(rem_lyrics) == "再见"
    assert any(n["type"] == "slur" for n in phr_rem["notes"])

    # 4. Daozi warning detection (Tone 3 -> Tone 1 with big downward leap -7 semitones)
    daozi_phrase = {
        "id": "phr_dz",
        "start": 0.0,
        "end": 1.0,
        "notes": [
            {"id": "n1", "start": 0.0, "end": 0.5, "midi": 72, "char": "好", "pinyin": "hao", "type": "lyric"},
            {"id": "n2", "start": 0.5, "end": 1.0, "midi": 64, "char": "天", "pinyin": "tian", "type": "lyric"},
        ],
    }
    _, warnings = reflow_phrase_notes(daozi_phrase, "好天")
    assert len(warnings) >= 1

    # 5. Scale Lock snapping (C major: [0, 2, 4, 5, 7, 9, 11])
    c_major = [0, 2, 4, 5, 7, 9, 11]
    assert snap_midi_to_scale(60, c_major) == 60
    assert snap_midi_to_scale(61, c_major) in (60, 62)  # C# snaps to C or D


def test_utf8_chinese_midi_roundtrip(tmp_path: Path) -> None:
    """Red Line #4: UTF-8 Chinese lyrics survive .mid write & read with 100% fidelity."""
    score = {
        "version": 1,
        "bpm": 118.0,
        "detected_key": {"root": "C", "mode": "major", "scale_pitch_classes": [0, 2, 4, 5, 7, 9, 11]},
        "transpose_vocal_semitones": -2,
        "transpose_inst_semitones": -2,
        "phrases": [
            {
                "id": "phr_001",
                "index": 0,
                "start": 0.5,
                "end": 2.5,
                "orig_lyrics": "原来你是我最想守护的风景",
                "new_lyrics": "原来你是我最想守护的风景",
                "dirty": False,
                "notes": [
                    {"id": "n1", "start": 0.5, "end": 0.8, "midi": 64, "char": "原", "pinyin": "yuan", "type": "lyric"},
                    {"id": "n2", "start": 0.8, "end": 1.1, "midi": 66, "char": "来", "pinyin": "lai", "type": "lyric"},
                    {"id": "n3", "start": 1.1, "end": 1.4, "midi": 67, "char": "-", "pinyin": "-", "type": "slur"},
                    {"id": "n4", "start": 1.4, "end": 1.8, "midi": 69, "char": "守", "pinyin": "shou", "type": "lyric"},
                    {"id": "n5", "start": 1.8, "end": 2.2, "midi": 71, "char": "护", "pinyin": "hu", "type": "lyric"},
                ],
            }
        ],
    }

    midi_path = tmp_path / "中文 歌词_ace.mid"
    export_score_to_midi(score, midi_path, apply_transpose=True)
    assert midi_path.is_file()

    reimported = import_midi_to_score(midi_path)
    assert abs(reimported["bpm"] - 118.0) < 0.2
    assert len(reimported["phrases"]) == 1
    notes = reimported["phrases"][0]["notes"]
    assert [n["char"] for n in notes] == ["原", "来", "-", "守", "护"]
    assert [n["type"] for n in notes] == ["lyric", "lyric", "slur", "lyric", "lyric"]
    # Verify transpose (-2 semitones) was applied on export
    assert [n["midi"] for n in notes] == [62, 64, 65, 67, 69]


def test_transcribe_score_and_krumhansl_key_detection(tmp_path: Path) -> None:
    sr = 48000
    # Synthesize 2-phrase C-major melody: (C4, E4, G4) [1.0s silence] (C5, G4, E4, C4)
    def tone(midi: int, dur: float) -> np.ndarray:
        hz = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        return (0.3 * np.sin(2.0 * np.pi * hz * t)).astype(np.float32)

    silence = np.zeros(int(sr * 1.0), dtype=np.float32)
    wav = np.concatenate(
        [
            tone(60, 0.45),
            tone(64, 0.45),
            tone(67, 0.45),
            silence,
            tone(72, 0.45),
            tone(67, 0.45),
            tone(64, 0.45),
            tone(60, 0.60),
        ]
    )
    vocal_path = tmp_path / "melody.wav"
    sf.write(str(vocal_path), wav, sr, subtype="FLOAT")

    res = run_transcribe_score_pipeline(
        {
            "vocal_path": str(vocal_path),
            "lyrics_text": "风吹过\n星光闪烁",
            "output_score_path": str(tmp_path / "score.json"),
        }
    )
    score = res["score"]
    assert score["version"] == 1
    assert len(score["phrases"]) == 2
    assert score["detected_key"]["root"] == "C"
    assert score["detected_key"]["mode"] == "major"
    assert score["detected_key"]["scale_pitch_classes"] == [0, 2, 4, 5, 7, 9, 11]

    # Direct Krumhansl check for A minor
    a_minor_notes = [
        {"midi": m, "start": i * 0.5, "end": (i + 1) * 0.5, "type": "lyric"}
        for i, m in enumerate([57, 60, 64, 57, 62, 64, 60, 57])
    ]
    key_am = detect_key_krumhansl(a_minor_notes)
    assert key_am["root"] == "A" and key_am["mode"] == "minor"


def test_svs_phrase_sha1_incremental_cache_and_stitch(tmp_path: Path, monkeypatch) -> None:
    """Red Line #9: modifying phrase 2 only re-renders phrase 2 and hits cache on phrase 1."""
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    score = {
        "version": 1,
        "bpm": 120.0,
        "transpose_vocal_semitones": 0,
        "phrases": [
            {
                "id": "phr_001",
                "index": 0,
                "start": 0.2,
                "end": 1.2,
                "orig_lyrics": "你好",
                "new_lyrics": "你好",
                "dirty": True,
                "rendered_wav": "",
                "notes": [
                    {"id": "p1_n1", "start": 0.2, "end": 0.7, "midi": 60, "char": "你", "pinyin": "ni", "type": "lyric"},
                    {"id": "p1_n2", "start": 0.7, "end": 1.2, "midi": 64, "char": "好", "pinyin": "hao", "type": "lyric"},
                ],
            },
            {
                "id": "phr_002",
                "index": 1,
                "start": 1.6,
                "end": 2.6,
                "orig_lyrics": "世界",
                "new_lyrics": "世界",
                "dirty": True,
                "rendered_wav": "",
                "notes": [
                    {"id": "p2_n1", "start": 1.6, "end": 2.1, "midi": 67, "char": "世", "pinyin": "shi", "type": "lyric"},
                    {"id": "p2_n2", "start": 2.1, "end": 2.6, "midi": 72, "char": "界", "pinyin": "jie", "type": "lyric"},
                ],
            },
        ],
    }

    cache_dir = tmp_path / "phrase_caches"
    out_wav = tmp_path / "rendered_lead.wav"

    # First render: both phrases rendered
    r1 = run_svs_render_pipeline(
        {
            "score": score,
            "cache_dir": str(cache_dir),
            "output_vocal_path": str(out_wav),
            "model_id": "mdl_test",
        }
    )
    assert r1["rendered_phrases"] == 2
    assert r1["cache_hits"] == 0
    assert out_wav.is_file()
    p1_cache_path = Path(r1["score"]["phrases"][0]["rendered_wav"])
    assert p1_cache_path.is_file()
    p1_mtime = p1_cache_path.stat().st_mtime

    time.sleep(0.05)

    # Edit ONLY phrase 2 -> mark dirty, change note pitch + lyric
    score2 = r1["score"]
    score2["phrases"][1]["dirty"] = True
    score2["phrases"][1]["new_lyrics"] = "星辰"
    score2["phrases"][1]["notes"][0]["char"] = "星"
    score2["phrases"][1]["notes"][0]["midi"] = 69

    r2 = run_svs_render_pipeline(
        {
            "score": score2,
            "cache_dir": str(cache_dir),
            "output_vocal_path": str(out_wav),
            "model_id": "mdl_test",
        }
    )
    assert r2["rendered_phrases"] == 1
    assert r2["cache_hits"] == 1
    # Phrase 1 cache file was untouched!
    assert Path(r2["score"]["phrases"][0]["rendered_wav"]) == p1_cache_path
    assert p1_cache_path.stat().st_mtime == p1_mtime
    # Stitched audio is valid 48kHz
    stitched, sr = sf.read(str(out_wav), dtype="float32")
    assert sr == 48000
    assert len(stitched) > 48000 * 2


def test_svs_partial_phrase_ids_skips_uncached_unselected(tmp_path: Path, monkeypatch) -> None:
    """Single-phrase audition (phrase_ids=['phr_001']) must NOT render uncached unselected phrases."""
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    score = {
        "version": 1,
        "bpm": 120.0,
        "transpose_vocal_semitones": 0,
        "phrases": [
            {
                "id": "phr_001",
                "index": 0,
                "start": 0.2,
                "end": 1.2,
                "orig_lyrics": "你好",
                "new_lyrics": "你好",
                "dirty": True,
                "rendered_wav": "",
                "notes": [
                    {"id": "p1_n1", "start": 0.2, "end": 0.7, "midi": 60, "char": "你", "pinyin": "ni", "type": "lyric"},
                    {"id": "p1_n2", "start": 0.7, "end": 1.2, "midi": 64, "char": "好", "pinyin": "hao", "type": "lyric"},
                ],
            },
            {
                "id": "phr_002",
                "index": 1,
                "start": 1.6,
                "end": 2.6,
                "orig_lyrics": "世界",
                "new_lyrics": "世界",
                "dirty": False,
                "rendered_wav": "",
                "notes": [
                    {"id": "p2_n1", "start": 1.6, "end": 2.1, "midi": 67, "char": "世", "pinyin": "shi", "type": "lyric"},
                    {"id": "p2_n2", "start": 2.1, "end": 2.6, "midi": 72, "char": "界", "pinyin": "jie", "type": "lyric"},
                ],
            },
        ],
    }

    cache_dir = tmp_path / "phrase_caches"
    out_wav = tmp_path / "rendered_lead.wav"
    stages: list[str] = []

    r1 = run_svs_render_pipeline(
        {
            "score": score,
            "phrase_ids": ["phr_001"],
            "cache_dir": str(cache_dir),
            "output_vocal_path": str(out_wav),
            "model_id": "mdl_test",
        },
        progress_cb=lambda stage, pct, msg, lvl: stages.append(stage),
    )
    assert r1["rendered_phrases"] == 1
    assert r1["cache_hits"] == 0
    assert "svs_guide" in stages
    assert Path(r1["score"]["phrases"][0]["rendered_wav"]).is_file()
    assert r1["score"]["phrases"][1]["rendered_wav"] == ""


def test_soulx_segment_meta_conversion_and_phoneme_safety() -> None:
    """Verify SoulX-Singer metadata conversion handles lyrics, slurs, rests, gaps, and umlauts."""
    from worker.pipelines.soulx_bridge import build_soulx_segment_meta, mandarin_chars_to_soulx_phones

    valid_phones = {
        "<SP>",
        "<UNK>",
        "zh_wo3",
        "zh_ai4",
        "zh_lu:4",
        "zh_nv3",
        "zh_nu:3",
        "zh_ce4",
    }
    phones = mandarin_chars_to_soulx_phones(["我", "爱", "绿", "女"], valid_phones)
    assert phones == ["zh_wo3", "zh_ai4", "zh_lu:4", "zh_nu:3"]

    phrase = {
        "id": "phr_test",
        "start": 10.0,
        "end": 12.2,
        "notes": [
            {"start": 10.1, "end": 10.5, "midi": 60, "char": "我", "type": "lyric"},
            {"start": 10.5, "end": 10.9, "midi": 62, "char": "-", "type": "slur"},
            {"start": 11.05, "end": 11.4, "midi": 64, "char": "爱", "type": "lyric"},
            {"start": 11.85, "end": 12.1, "midi": 65, "char": "绿", "type": "lyric"},
        ],
    }
    built = build_soulx_segment_meta(phrase, valid_phones, transpose_semitones=-2, tail_pad_sec=0.25, head_pad_sec=0.15)
    assert built is not None
    meta, dur = built
    assert abs(dur - 2.2) < 1e-6
    ph_list = meta["phoneme"].split()
    type_list = meta["note_type"].split()
    pitch_list = meta["note_pitch"].split()
    # Short 0.15s gap between slur and 爱 is merged (no mid <SP>); long 0.45s gap before 绿 inserts <SP>
    assert ph_list[0] == "<SP>" and type_list[0] == "1"
    assert ph_list.count("zh_wo3") == 2
    assert ph_list[ph_list.index("zh_wo3") + 2] == "zh_ai4"
    assert ph_list[ph_list.index("zh_ai4") + 1] == "<SP>"
    assert ph_list[ph_list.index("zh_ai4") + 2] == "zh_lu:4"
    assert pitch_list[ph_list.index("zh_wo3")] == "58"
    assert pitch_list[ph_list.index("zh_wo3") + 1] == "60"


def test_lrc_timestamp_parsing_and_phrase_alignment(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from app.server import create_app
    from app.services.lyric_lookup import parse_lrc_lines
    from worker.pipelines.transcribe_score import align_lrc_timestamps_to_notes, parse_timestamped_lrc

    lrc = """[ti:晴天]
[00:00.00]晴天 - 周杰伦 (Jay Chou)
[00:00.51]词：方文山
[00:01.00]曲：周杰伦
[00:01.40]录音工程师黎偌天Rzali
[00:01.70]混音工程师Cortelyou
[00:02.00]故事的小黄花
[00:04.20]从出生那年就飘着
"""
    lines = parse_lrc_lines(lrc)
    assert [ln["text"] for ln in lines] == ["故事的小黄花", "从出生那年就飘着"]
    assert lines[0]["start"] == 2.0

    parsed_w = parse_timestamped_lrc(lrc)
    assert len(parsed_w) == 2

    notes = [
        {"start": 2.0, "end": 2.3, "midi": 60},
        {"start": 2.3, "end": 2.6, "midi": 62},
        {"start": 2.6, "end": 3.0, "midi": 64},
        {"start": 4.2, "end": 4.5, "midi": 65},
        {"start": 4.5, "end": 5.0, "midi": 67},
    ]
    phrases = align_lrc_timestamps_to_notes(notes, parsed_w)
    assert len(phrases) == 2
    assert phrases[0]["orig_lyrics"] == "故事的小黄花"
    assert phrases[1]["orig_lyrics"] == "从出生那年就飘着"
    assert len(phrases[0]["notes"]) >= 6

    # Settings API masks secret key
    app = create_app(data_dir=tmp_path / "data")
    client = TestClient(app)
    r1 = client.put("/api/settings", json={"yaohud_api_key": "ABCD12345678XYZ"}).json()
    assert r1["settings"]["has_yaohud_key"] is True
    assert r1["settings"]["yaohud_key_preview"] == "ABCD***XYZ"

