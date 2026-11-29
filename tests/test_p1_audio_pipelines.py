"""P1 automated tests: 3-stage separation, 80/20 dataset QC, RVC FAISS 768-dim, pitch advisor, auto_mix."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from app.services.pitch_advisor import advise_pitch_shift
from worker.pipelines.auto_mix import run_auto_mix_pipeline
from worker.pipelines.dataset_qc import (
    TARGET_SR,
    SliceCandidate,
    apply_80_20_golden_ratio,
    run_dataset_qc_pipeline,
)
from worker.pipelines.rvc_core.faiss_index import build_faiss_index, retrieve_with_faiss_index
from worker.pipelines.rvc_core.features import FEATURE_DIM
from worker.pipelines.rvc_core.trainer import OverfittingMonitor, preprocess_and_index_dataset
from worker.pipelines.separate import run_separate_pipeline


def _make_sine_wav(path: Path, freq_hz: float, duration_sec: float, sr: int = 48000, amp: float = 0.25) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    sf.write(str(path), wave, sr, subtype="FLOAT")
    return path


def test_three_stage_separation_serial_contract(tmp_path: Path) -> None:
    """Verify 3-stage separation loads models strictly one by one and outputs all 5 stems."""
    src = _make_sine_wav(tmp_path / "song.wav", 440.0, 1.0)
    loaded_models: list[str] = []

    class FakeSeparator:
        def __init__(self, output_dir: str, output_format: str, model_file_dir: str) -> None:
            self.output_dir = Path(output_dir)
            self.model_name = ""

        def load_model(self, model_filename: str) -> None:
            self.model_name = model_filename
            loaded_models.append(model_filename)

        def separate(self, input_path: str) -> list[str]:
            if "karaoke" in self.model_name.lower():
                p1 = self.output_dir / "track_(Vocals)_karaoke.wav"
                p2 = self.output_dir / "track_(Instrumental)_backing.wav"
            elif "dereverb" in self.model_name.lower():
                p1 = self.output_dir / "track_(NoReverb)_dry.wav"
                p2 = self.output_dir / "track_(Reverb).wav"
            else:
                p1 = self.output_dir / "track_(Vocals)_main.wav"
                p2 = self.output_dir / "track_(Instrumental)_main.wav"
            _make_sine_wav(p1, 440.0, 1.0)
            _make_sine_wav(p2, 220.0, 1.0)
            return [str(p1), str(p2)]

    out = run_separate_pipeline(
        {"input_path": str(src), "output_dir": str(tmp_path / "stems"), "models_cache_dir": str(tmp_path / "cache")},
        separator_factory=FakeSeparator,
    )
    assert len(loaded_models) == 3
    for key in ("vocals_all", "instrumental", "lead_raw", "backing_harmonies", "lead_dry"):
        assert Path(out[key]).is_file(), f"Missing stem: {key}"


def test_dataset_qc_80_20_ratio_and_vocal_range_profile(tmp_path: Path) -> None:
    # Unit test exact 80/20 cap: 100s singing + 80s speech -> speech capped to <= 25s (<= 20% of total)
    song_cands = [SliceCandidate("song_mid", f"s{i}", np.zeros(10, np.float32), 10.0, 20.0) for i in range(10)]
    speech_cands = [
        SliceCandidate("speech", f"sp{i}", np.zeros(10, np.float32), 5.0, float(10 + i)) for i in range(16)
    ]
    _, kept_speech, stats = apply_80_20_golden_ratio(song_cands, speech_cands)
    assert stats["total_song_sec"] == 100.0
    assert stats["total_speech_sec"] <= 25.0
    assert stats["speech_ratio"] <= 0.2001
    assert stats["speech_capped"] is True
    # Highest SNR speech slices should be retained first
    assert all(c.snr_db >= 21.0 for c in kept_speech)

    # End-to-end QC pipeline with real synthesized singing (A4=440Hz, E4=329.6Hz) + speech
    song_low = _make_sine_wav(tmp_path / "low.wav", 220.0, 6.0)
    song_high = _make_sine_wav(tmp_path / "high.wav", 440.0, 6.0)
    speech = _make_sine_wav(tmp_path / "speech.wav", 150.0, 8.0)

    res = run_dataset_qc_pipeline(
        {
            "files": [
                {"path": str(song_low), "tag": "song_low"},
                {"path": str(song_high), "tag": "song_high"},
                {"path": str(speech), "tag": "speech"},
            ],
            "output_dir": str(tmp_path / "qc_out"),
            "skip_auto_rescue": True,
        }
    )
    assert res["speech_ratio"] <= 0.205
    profile_path = Path(res["model_profile_path"])
    assert profile_path.is_file()
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    assert "p50" in profile["midi_percentiles"]
    # 220Hz is MIDI 57, 440Hz is MIDI 69 -> median should sit between 56 and 70
    assert 56.0 <= profile["midi_percentiles"]["p50"] <= 70.0


def test_rvc_768_preprocess_faiss_build_and_retrieve(tmp_path: Path) -> None:
    ds_dir = tmp_path / "slices"
    ds_dir.mkdir()
    _make_sine_wav(ds_dir / "0001.wav", 330.0, 4.0)
    _make_sine_wav(ds_dir / "0002.wav", 440.0, 4.0)

    prep = preprocess_and_index_dataset(
        ds_dir,
        tmp_path / "rvc_work",
        model_name="singer_test",
        sample_rate=48000,
    )
    idx_path = Path(prep["index_info"]["index_path"])
    assert idx_path.is_file()
    assert prep["index_info"]["dim"] == FEATURE_DIM

    # Query FAISS index and verify Red Line #5 log output + 768-dim validation
    query = np.random.default_rng(42).normal(size=(12, FEATURE_DIM)).astype(np.float32)
    logs: list[str] = []
    blended, meta = retrieve_with_faiss_index(query, idx_path, index_rate=0.70, log_fn=logs.append)
    assert blended.shape == (12, FEATURE_DIM)
    assert meta["applied"] is True
    assert meta["dim"] == FEATURE_DIM
    assert any("dim=768" in line for line in logs)

    # Verify OverfittingMonitor detects 3 consecutive rising validation losses
    mon = OverfittingMonitor(patience=3)
    assert mon.record(25, 0.50) is True
    assert mon.record(50, 0.42) is True
    assert mon.record(75, 0.44) is False
    assert mon.record(100, 0.46) is False
    assert mon.record(125, 0.49) is False
    assert mon.overfitting_detected is True
    assert mon.best_epoch == 50


def test_pitch_advisor_same_and_cross_gender() -> None:
    # Male singer (comfort MIDI p05=45, p50=55, p95=64)
    male_profile = {"midi_percentiles": {"p05": 45.0, "p15": 49.0, "p50": 55.0, "p85": 60.0, "p95": 64.0}}
    # Female song (p05=58, p50=68, p95=77) -> ~13 semitones higher -> should advise cross-gender octave shift
    female_score = {
        "phrases": [
            {
                "id": "p1",
                "notes": [
                    {"midi": m, "type": "lyric"} for m in [58, 62, 65, 68, 70, 74, 77]
                ],
            }
        ]
    }
    adv = advise_pitch_shift(male_profile, female_score)
    assert adv["is_cross_gender"] is True
    assert -5 <= adv["transpose_inst_semitones"] <= 5
    assert adv["transpose_vocal_semitones"] - adv["transpose_inst_semitones"] == -12

    # Same-gender slightly high song (+3 semitones above comfort) -> advise -3 for both vocal & inst
    same_score = {
        "phrases": [
            {"id": "p1", "notes": [{"midi": m, "type": "lyric"} for m in [48, 52, 55, 58, 61, 64, 67]]}
        ]
    }
    adv2 = advise_pitch_shift(male_profile, same_score)
    assert adv2["is_cross_gender"] is False
    assert adv2["transpose_vocal_semitones"] == adv2["transpose_inst_semitones"]
    assert -5 <= adv2["transpose_inst_semitones"] <= -1


def test_auto_mix_pipeline_loudness_and_harmony(tmp_path: Path) -> None:
    vocal = _make_sine_wav(tmp_path / "vocal.wav", 440.0, 2.5, amp=0.25)
    inst = _make_sine_wav(tmp_path / "inst.wav", 220.0, 2.5, amp=0.20)
    harm = _make_sine_wav(tmp_path / "harm.wav", 554.37, 2.5, amp=0.15)

    out_same = run_auto_mix_pipeline(
        {
            "vocal_path": str(vocal),
            "instrumental_path": str(inst),
            "backing_harmonies_path": str(harm),
            "output_path": str(tmp_path / "mix_same.wav"),
            "transpose_vocal_semitones": -2,
            "transpose_inst_semitones": -2,
            "loudness_preset": "streaming",
        }
    )
    assert Path(out_same["output_path"]).is_file()
    assert out_same["harmony_mixed"] is True
    assert out_same["is_cross_gender"] is False
    assert out_same["peak_dbfs"] <= -0.9  # -1.0 dBFS safety limiter
    assert -17.0 <= out_same["measured_lufs"] <= -11.0

    # Cross-gender cover -> backing harmonies muted by default
    out_cross = run_auto_mix_pipeline(
        {
            "vocal_path": str(vocal),
            "instrumental_path": str(inst),
            "backing_harmonies_path": str(harm),
            "output_path": str(tmp_path / "mix_cross.wav"),
            "transpose_vocal_semitones": -12,
            "transpose_inst_semitones": 0,
            "loudness_preset": "hot",
        }
    )
    assert out_cross["is_cross_gender"] is True
    assert out_cross["harmony_mixed"] is False
    assert out_cross["peak_dbfs"] <= -0.9
