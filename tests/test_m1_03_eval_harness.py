"""Automated verification for scripts/eval_m1_three_way.py (M1-03 listening harness)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from scripts.eval_m1_three_way import run_three_way_eval


def test_m1_03_three_way_eval_harness_generates_blind_loudness_matched_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    sr = 48000

    def tone(midi: int, dur: float) -> np.ndarray:
        hz = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        return (0.28 * np.sin(2.0 * np.pi * hz * t)).astype(np.float32)

    wav = np.concatenate([tone(60, 0.5), tone(64, 0.5), tone(67, 0.6)])
    vocal = tmp_path / "dry_clip.wav"
    sf.write(str(vocal), wav, sr, subtype="PCM_16")

    out_dir = tmp_path / "m1_eval_out"
    summary = run_three_way_eval(
        vocal_path=vocal,
        out_dir=out_dir,
        lyrics_text="晚风吹过车站",
        transpose_semitones=-2,
        seed=123,
        sample_label="verse_clean",
        require_rvc=False,
    )

    assert summary["ok"] is True
    assert set(summary["variants"].keys()) == {"direct", "f0_melody", "midi_score"}
    assert len(summary["blind_key"]) == 3
    for key_info in summary["blind_key"].values():
        assert Path(key_info["blind_wav"]).is_file()
        assert key_info["duration_sec"] > 0.5
        assert key_info["method"] == "pyloudnorm_ebu_r128"
        assert key_info["loudness_matched"] is True
        assert abs(key_info["actual_lufs"] - (-16.0)) <= 0.5
    assert (out_dir / "eval_summary.json").is_file()
    assert (out_dir / "listening_report.md").is_file()
    report_txt = (out_dir / "listening_report.md").read_text(encoding="utf-8")
    assert "verse_clean" in report_txt
    assert "candidate_A" in report_txt
