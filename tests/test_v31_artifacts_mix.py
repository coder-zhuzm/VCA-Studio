"""V3.1 Q08 regression tests: separated artifact detection (source clipping, new spikes, seam pops, sustained narrowband, feedback), positive/negative singing cases, PCM preservation, and true-peak readback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.services.v3_audio_splice import splice_candidates_onto_direct_a
from vca_candidate import detect_audio_artifacts, measure_true_peak_dbtp
from worker.pipelines.auto_mix import run_auto_mix_pipeline
from worker.pipelines.phrase_diagnostics import diagnose_cover_phrases

SR = 48000


def _write_wav(path: Path, wav: np.ndarray, sr: int = SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")
    return path


def test_q08_positive_and_negative_cases_high_note_sibilance_spike_narrowband_clipping() -> None:
    """Q08: distinguish clipped source, new model spike, sustained narrowband, feedback; never falsely flag high sustained note, normal sibilance, or vibrato."""
    dur = 1.2
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    # 1. Negative case A: High sustained note (C6 = 1046.5 Hz + harmonics 2x, 3x) with matching F0 -> MUST NOT flag narrowband or spike!
    f0_high = np.full(120, 1046.5, dtype=np.float64)
    high_note = (
        0.24 * np.sin(2.0 * np.pi * 1046.5 * t)
        + 0.12 * np.sin(2.0 * np.pi * 2093.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 3139.5 * t)
    ).astype(np.float32)
    res_high = detect_audio_artifacts(high_note, SR, ref_wav=high_note, ref_sr=SR, f0_hz=f0_high, hop_sec=0.01)
    assert res_high["sustained_narrowband"] is False
    assert res_high["model_new_spike"] is False
    assert res_high["source_clipped"] is False

    # 2. Negative case B: Normal sibilance (band-limited 5.5-8.5 kHz fricative burst) -> MUST NOT flag narrowband or spike!
    rng = np.random.default_rng(11)
    from scipy import signal as sp_signal

    sos_sib = sp_signal.butter(4, [5500.0, 8500.0], btype="bandpass", fs=SR, output="sos")
    sib_noise = sp_signal.sosfilt(sos_sib, rng.normal(0, 1, n)).astype(np.float32)
    sib_noise = sib_noise / (np.max(np.abs(sib_noise)) + 1e-6) * 0.14
    sib_vocal = (0.20 * np.sin(2.0 * np.pi * 300.0 * t) + sib_noise).astype(np.float32)
    res_sib = detect_audio_artifacts(sib_vocal, SR, ref_wav=sib_vocal, ref_sr=SR, f0_hz=np.full(120, 300.0), hop_sec=0.01)
    assert res_sib["sustained_narrowband"] is False
    assert res_sib["model_new_spike"] is False

    # 3. Negative case C: Natural vibrato -> MUST NOT flag sustained narrowband!
    f0_vib = 440.0 * (2.0 ** (0.65 * np.sin(2.0 * np.pi * 5.5 * np.arange(120) * 0.01) / 12.0))
    inst_f = np.repeat(f0_vib, SR // 100)[:n]
    ph = np.cumsum(2.0 * np.pi * inst_f / SR)
    vib_wav = (0.24 * np.sin(ph) + 0.10 * np.sin(2.0 * ph)).astype(np.float32)
    res_vib = detect_audio_artifacts(vib_wav, SR, ref_wav=vib_wav, ref_sr=SR, f0_hz=f0_vib, hop_sec=0.01)
    assert res_vib["sustained_narrowband"] is False
    assert res_vib["model_new_spike"] is False

    # 4. Positive case A: Model-introduced transient spike (NOT in ref_wav) -> model_new_spike=True
    clean_base = (0.12 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    spiked = clean_base.copy()
    spiked[int(SR * 0.50)] = 0.92  # sharp single-sample impulse pop
    spiked[int(SR * 0.50) + 1] = -0.88
    res_spike = detect_audio_artifacts(spiked, SR, ref_wav=clean_base, ref_sr=SR, f0_hz=np.full(120, 300.0), hop_sec=0.01)
    assert res_spike["model_new_spike"] is True
    assert res_spike["source_clipped"] is False

    # 5. Positive case B: Sustained abnormal narrowband whistle (4350 Hz steady tone unrelated to 300 Hz F0) -> flagged ONLY (auto_notch_applied=False)
    whistle = (clean_base + 0.16 * np.sin(2.0 * np.pi * 4350.0 * t)).astype(np.float32)
    res_nb = detect_audio_artifacts(whistle, SR, ref_wav=clean_base, ref_sr=SR, f0_hz=np.full(120, 300.0), hop_sec=0.01)
    assert res_nb["sustained_narrowband"] is True
    assert res_nb["auto_notch_applied"] is False

    # 6. Positive case C: Source already clipped -> source_clipped=True & explicit non-restoration notice!
    clipped_src = np.clip(2.2 * np.sin(2.0 * np.pi * 300.0 * t), -1.0, 1.0).astype(np.float32)
    res_clip = detect_audio_artifacts(clipped_src, SR, ref_wav=clipped_src, ref_sr=SR, f0_hz=np.full(120, 300.0), hop_sec=0.01)
    assert res_clip["source_clipped"] is True
    assert "不宣称已完全还原" in res_clip["source_clipping_notice"]

    # 7. Positive case D: Monitor feedback (narrowband tone growing >= +4 dB over >= 0.35s) -> monitor_feedback=True
    fb_env = np.linspace(0.05, 0.35, n, dtype=np.float32)
    fb_wav = (clean_base + fb_env * np.sin(2.0 * np.pi * 3850.0 * t)).astype(np.float32)
    res_fb = detect_audio_artifacts(fb_wav, SR, ref_wav=clean_base, ref_sr=SR, f0_hz=np.full(120, 300.0), hop_sec=0.01)
    assert res_fb["sustained_narrowband"] is True
    assert res_fb["monitor_feedback"] is True
    assert res_fb["auto_notch_applied"] is False


def test_q08_seam_pop_detection_and_pcm_edit_leaves_outside_samples_untouched(tmp_path: Path) -> None:
    """Q08: PCM splice never adjusts whole-track gain outside edited spans, and detects seam pops."""
    t = np.linspace(0.0, 3.0, SR * 3, endpoint=False, dtype=np.float32)
    a_wav = (0.20 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    a_path = _write_wav(tmp_path / "a.wav", a_wav)
    # Candidate clip with valid 1.0s audio
    c_wav = (0.20 * np.sin(2.0 * np.pi * 330.0 * t[:SR])).astype(np.float32)
    c_path = _write_wav(tmp_path / "c.wav", c_wav)
    out_path = tmp_path / "spliced.wav"

    info = splice_candidates_onto_direct_a(
        direct_vocal_a_path=a_path,
        replacements=[{"phrase_id": "phr_1", "start": 1.0, "end": 2.0, "wav_path": str(c_path)}],
        output_path=out_path,
    )
    a_read, _ = sf.read(str(a_path), dtype="float32")
    s_read, _ = sf.read(str(out_path), dtype="float32")
    # Outside [1.0s, 2.0s] MUST be bit-identical (zero whole-track gain adjustment!)
    assert np.array_equal(s_read[:SR], a_read[:SR])
    assert np.array_equal(s_read[2 * SR :], a_read[2 * SR :])
    assert info["seam_check"]["seam_pop_detected"] is False

    # Inject hard step discontinuity at sample 48000 -> seam_pop detected
    popped = a_wav.copy()
    popped[SR:] = -0.85  # massive DC step discontinuity right at seam!
    seam_res = detect_audio_artifacts(popped, SR, seam_samples=[SR])
    assert seam_res["seam_pop"] is True


def test_q08_master_mix_true_peak_readback_and_unverified_when_no_meter(tmp_path: Path) -> None:
    """Q08: mastered mix reads back true peak <= -1.0 dBTP with tool recorded; sample peak != true peak; missing meter -> '未验证'."""
    t = np.linspace(0.0, 2.0, SR * 2, endpoint=False, dtype=np.float32)
    # Construct hot inter-sample-peak signal (pi/4 phase 12kHz tone near full scale)
    vocal = (0.75 * np.sin(2.0 * np.pi * 330.0 * t) + 0.35 * np.sin(2.0 * np.pi * 12000.0 * t + np.pi / 4.0)).astype(np.float32)
    inst = (0.45 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    v_p = _write_wav(tmp_path / "vocal.wav", vocal)
    i_p = _write_wav(tmp_path / "inst.wav", inst)
    out_p = tmp_path / "master.wav"

    res = run_auto_mix_pipeline(
        {
            "vocal_path": str(v_p),
            "instrumental_path": str(i_p),
            "output_path": str(out_p),
            "loudness_preset": "hot",
        }
    )
    tp = res["true_peak_readback"]
    assert tp["verified"] is True
    assert tp["tool"] in ("ffmpeg_ebur128_true_peak", "scipy_4x_itu1770_true_peak")
    assert tp["true_peak_dbtp"] is not None
    assert tp["true_peak_dbtp"] <= -1.0 + 0.05
    assert tp["passed"] is True

    # When no verified true-peak meter is available -> MUST report '未验证' and NOT substitute sample_peak_dbfs!
    tp_unv = measure_true_peak_dbtp(out_p, allow_ffmpeg=False, allow_scipy=False)
    assert tp_unv["verified"] is False
    assert tp_unv["status"] == "未验证"
    assert tp_unv["true_peak_dbtp"] is None
    assert tp_unv["sample_peak_dbfs"] is not None


def test_q08_diagnostics_marks_sustained_narrowband_without_auto_notch(tmp_path: Path) -> None:
    """Q08: phrase_diagnostics flags sustained narrowband tone as hint-only without auto-notching."""
    t = np.linspace(0.0, 1.2, int(SR * 1.2), endpoint=False, dtype=np.float32)
    clean = (0.20 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    whistle = (clean + 0.16 * np.sin(2.0 * np.pi * 4350.0 * t)).astype(np.float32)
    src_p = _write_wav(tmp_path / "src.wav", clean)
    dir_p = _write_wav(tmp_path / "dir.wav", whistle)

    score = {
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [300.0] * 120},
        "phrases": [
            {
                "id": "phr_nb",
                "start": 0.0,
                "end": 1.2,
                "orig_lyrics": "窄带测试",
                "lyrics_source": "confirmed",
                "lyrics_confirmed": True,
                "notes": [{"start": 0.0, "end": 1.2, "midi": 62, "char": "窄", "type": "lyric"}],
            }
        ],
    }
    diags = diagnose_cover_phrases(score=score, source_vocal_path=str(src_p), direct_vocal_path=str(dir_p))
    assert diags[0]["flagged"] is True
    assert diags[0]["issue_type"] == "sustained_narrowband"
    assert diags[0]["suggested_action"] == "keep_direct"
    assert diags[0]["metrics"]["auto_notch_applied"] is False
