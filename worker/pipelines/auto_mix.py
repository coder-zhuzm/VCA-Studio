"""Studio-grade automated vocal mixing & mastering pipeline (Section 4.6).

Implements:
  1. Lossless instrumental & harmony pitch shifting via `pyrubberband` (with ffmpeg rubberband / scipy fallback)
  2. `pedalboard` vocal effects chain:
     - HighpassFilter(90 Hz)
     - De-esser (6.8 kHz narrow cut) + Mud cut (260 Hz, -2.5 dB, Q=1.5) + Air HighShelf (10 kHz, +2.0 dB)
     - Dual-stage compression (threshold=-18 dB, ratio=3.5, attack=8ms, release=80ms + gentle leveler)
     - Plate reverb with 25ms pre-delay + high-cut filter (or IR convolution if provided)
  3. Smart backing harmony mix-in:
     - Same-gender (|vocal_shift - inst_shift| < 6): mix at -5.0 dB
     - Cross-gender (|vocal_shift - inst_shift| >= 6): mute by default
  4. Master bus loudness normalization via `pyloudnorm` (-10.5 LUFS hot / -14.0 LUFS streaming)
     + `pedalboard.Limiter(threshold_db=-1.0)` true-peak safety limiter.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal

ProgressCallback = Callable[[str, float, str, str], None]

TARGET_SR = 48000
LOUDNESS_PRESETS = {
    "hot": -10.5,        # 短视频/热歌
    "streaming": -14.0,  # 流媒体标准
}


def _db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _load_stereo_48k(path: Path, target_sr: int = TARGET_SR) -> np.ndarray:
    """Load audio as float32 stereo shape (2, N) at target_sr."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    # soundfile returns (N, C)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if sr != target_sr:
        gcd = int(np.gcd(sr, target_sr))
        data = signal.resample_poly(data, target_sr // gcd, sr // gcd, axis=0).astype(np.float32)
    return data.T.copy()  # (2, N)


def _find_ffmpeg() -> str | None:
    """Locate ffmpeg executable from PATH or current Python environment Scripts/bin."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    exe_dir = Path(sys.executable).resolve().parent
    for name in ("ffmpeg.exe", "ffmpeg"):
        cand = exe_dir / name
        if cand.is_file():
            return str(cand)
    return None


def time_stretch_and_pitch_shift_audio(
    audio_2xn: np.ndarray,
    sr: int,
    tempo_ratio: float,
    semitones: float,
) -> np.ndarray:
    """Formant-preserving time-stretch + pitch-shift via pyrubberband, ffmpeg rubberband, or librosa.

    `tempo_ratio > 1.0` speeds up (shortens) the audio; `tempo_ratio < 1.0` slows down (lengthens).
    """
    tempo_ratio = float(np.clip(tempo_ratio, 0.25, 4.0))
    semitones = float(np.clip(semitones, -16.0, 16.0))
    if abs(tempo_ratio - 1.0) < 0.02 and abs(semitones) < 0.1:
        return audio_2xn

    # 1. Preferred: pyrubberband (when rubberband-cli is on PATH)
    try:
        import pyrubberband as pyrb

        work = audio_2xn.T
        if abs(tempo_ratio - 1.0) >= 0.02:
            work = pyrb.time_stretch(work, sr, tempo_ratio)
        if abs(semitones) >= 0.1:
            work = pyrb.pitch_shift(work, sr, semitones)
        if work.ndim == 1:
            work = np.stack([work, work], axis=1)
        return work.T.astype(np.float32)
    except Exception:
        pass

    # 2. ffmpeg with librubberband (preserves vocal formants and crisp consonant transients)
    ffmpeg = _find_ffmpeg()
    if ffmpeg:
        pitch_ratio = 2.0 ** (semitones / 12.0)
        with tempfile.TemporaryDirectory() as tmp:
            in_p = Path(tmp) / "in.wav"
            out_p = Path(tmp) / "out.wav"
            sf.write(str(in_p), audio_2xn.T, sr, subtype="FLOAT")
            af = (
                f"rubberband=tempo={tempo_ratio:.6f}:pitch={pitch_ratio:.6f}"
                ":formant=preserved:transients=crisp"
            )
            proc = subprocess.run(
                [ffmpeg, "-y", "-i", str(in_p), "-af", af, "-ar", str(sr), "-c:a", "pcm_f32le", str(out_p)],
                capture_output=True,
                timeout=120,
            )
            if proc.returncode == 0 and out_p.is_file():
                return _load_stereo_48k(out_p, sr)

    # 3. librosa phase-vocoder fallback (never use raw np.interp which shifts formants)
    try:
        import librosa

        out_ch: list[np.ndarray] = []
        for ch in range(audio_2xn.shape[0]):
            y = audio_2xn[ch].astype(np.float32)
            if abs(tempo_ratio - 1.0) >= 0.02 and len(y) >= 256:
                y = librosa.effects.time_stretch(y, rate=tempo_ratio)
            if abs(semitones) >= 0.1 and len(y) >= 256:
                y = librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)
            out_ch.append(y.astype(np.float32))
        min_len = min(len(c) for c in out_ch)
        return np.stack([c[:min_len] for c in out_ch], axis=0).astype(np.float32)
    except Exception:
        return audio_2xn


def pitch_shift_audio(audio_2xn: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Lossless pitch shift using pyrubberband (R3), falling back to ffmpeg rubberband or librosa."""
    if abs(semitones) < 1e-4:
        return audio_2xn

    # 1. Preferred: pyrubberband
    try:
        import pyrubberband as pyrb

        shifted = pyrb.pitch_shift(audio_2xn.T, sr, semitones)
        if shifted.ndim == 1:
            shifted = np.stack([shifted, shifted], axis=1)
        return shifted.T.astype(np.float32)
    except Exception:
        pass

    # 2. Fallback: ffmpeg rubberband filter or asetrate+atempo
    ffmpeg = _find_ffmpeg()
    if ffmpeg:
        pitch_ratio = 2.0 ** (semitones / 12.0)
        with tempfile.TemporaryDirectory() as tmp:
            in_p = Path(tmp) / "in.wav"
            out_p = Path(tmp) / "out.wav"
            sf.write(str(in_p), audio_2xn.T, sr, subtype="FLOAT")
            # Try rubberband filter first, then asetrate+atempo
            for af in (
                f"rubberband=pitch={pitch_ratio:.6f}:formant=preserved",
                f"asetrate={int(round(sr * pitch_ratio))},aresample={sr},atempo={1.0 / pitch_ratio:.6f}",
            ):
                proc = subprocess.run(
                    [ffmpeg, "-y", "-i", str(in_p), "-af", af, "-ar", str(sr), "-c:a", "pcm_f32le", str(out_p)],
                    capture_output=True,
                    timeout=120,
                )
                if proc.returncode == 0 and out_p.is_file():
                    return _load_stereo_48k(out_p, sr)

    # 3. librosa fallback
    try:
        import librosa

        out_ch = [librosa.effects.pitch_shift(audio_2xn[ch].astype(np.float32), sr=sr, n_steps=semitones) for ch in range(audio_2xn.shape[0])]
        return np.stack(out_ch, axis=0).astype(np.float32)
    except Exception:
        pass

    # 4. Last-resort pure-DSP fallback
    ratio = 2.0 ** (semitones / 12.0)
    n_orig = audio_2xn.shape[1]
    n_resampled = max(1, int(round(n_orig / ratio)))
    shifted = signal.resample(audio_2xn, n_resampled, axis=1)
    out = signal.resample(shifted, n_orig, axis=1).astype(np.float32)
    return out


def apply_vocal_chain(
    vocal_2xn: np.ndarray,
    sr: int,
    *,
    reverb_wet: float = 0.18,
    pre_delay_ms: float = 25.0,
    ir_path: str = "",
) -> np.ndarray:
    """Apply studio vocal effects chain using Spotify's `pedalboard`."""
    from pedalboard import (
        Compressor,
        Convolution,
        HighpassFilter,
        HighShelfFilter,
        LowpassFilter,
        PeakFilter,
        Pedalboard,
        Reverb,
    )

    dry_board = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=90.0),
            # De-esser narrow attenuation in sibilance band (5.5kHz - 8.5kHz)
            PeakFilter(cutoff_frequency_hz=6800.0, gain_db=-3.0, q=2.5),
            # Mud cut
            PeakFilter(cutoff_frequency_hz=260.0, gain_db=-2.5, q=1.5),
            # Air lift
            HighShelfFilter(cutoff_frequency_hz=10000.0, gain_db=2.0),
            # Dual-stage vocal compression
            Compressor(threshold_db=-18.0, ratio=3.5, attack_ms=8.0, release_ms=80.0),
            Compressor(threshold_db=-12.0, ratio=2.0, attack_ms=20.0, release_ms=150.0),
        ]
    )
    processed_dry = dry_board(vocal_2xn.astype(np.float32), sr)

    if reverb_wet <= 0.0:
        return processed_dry

    # Pre-delayed parallel wet reverb bus with high-cut filter
    pre_delay_samples = int(round(sr * (pre_delay_ms / 1000.0)))
    delayed = np.zeros_like(processed_dry)
    if pre_delay_samples < processed_dry.shape[1]:
        delayed[:, pre_delay_samples:] = processed_dry[:, : processed_dry.shape[1] - pre_delay_samples]

    if ir_path and Path(ir_path).is_file():
        wet_board = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=180.0),
                LowpassFilter(cutoff_frequency_hz=6500.0),
                Convolution(impulse_response_filename=str(ir_path), mix=1.0),
            ]
        )
    else:
        wet_board = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=180.0),
                LowpassFilter(cutoff_frequency_hz=6500.0),
                Reverb(room_size=0.45, damping=0.55, wet_level=1.0, dry_level=0.0, width=0.85),
            ]
        )
    wet_sig = wet_board(delayed, sr)
    return (0.88 * processed_dry + float(reverb_wet) * wet_sig).astype(np.float32)


def master_bus_normalize(
    mix_2xn: np.ndarray,
    sr: int,
    *,
    target_lufs: float = -14.0,
    limiter_threshold_db: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Normalize integrated loudness with pyloudnorm and apply true-peak safety Limiter."""
    from pedalboard import Limiter, Pedalboard

    # pyloudnorm expects (N, C)
    mix_nxc = mix_2xn.T.astype(np.float64)
    meter = pyln.Meter(sr)
    if mix_nxc.shape[0] > int(sr * 0.45):
        loudness = float(meter.integrated_loudness(mix_nxc))
    else:
        rms = float(np.sqrt(np.mean(mix_nxc ** 2) + 1e-12))
        loudness = 20.0 * float(np.log10(rms + 1e-12))

    if np.isfinite(loudness) and loudness > -70.0:
        gain_db = target_lufs - loudness
        gain_db = float(np.clip(gain_db, -18.0, 24.0))
        norm_2xn = (mix_2xn * _db_to_gain(gain_db)).astype(np.float32)
    else:
        norm_2xn = mix_2xn.astype(np.float32)

    limiter = Pedalboard([Limiter(threshold_db=limiter_threshold_db, release_ms=60.0)])
    limited = limiter(norm_2xn, sr)

    # pedalboard.Limiter applies internal makeup gain; trim back down to exact target_lufs
    # without ever boosting peaks above limiter_threshold_db.
    if limited.shape[1] > int(sr * 0.45):
        post_lufs = float(meter.integrated_loudness(limited.T.astype(np.float64)))
        if np.isfinite(post_lufs) and post_lufs > target_lufs + 0.25:
            trim_db = target_lufs - post_lufs
            limited = (limited * _db_to_gain(trim_db)).astype(np.float32)

    # Hard safety clip at limiter_threshold_db and true-peak guard via 4x oversampling (Q08)
    ceil_lin = _db_to_gain(limiter_threshold_db)
    limited = np.clip(limited, -ceil_lin, ceil_lin).astype(np.float32)
    if limited.size > 0:
        over4 = signal.resample_poly(limited.astype(np.float64), 4, 1, axis=1)
        tp_lin = float(np.max(np.abs(over4)))
        if tp_lin > ceil_lin:
            # Trim slightly below ceiling so post-PCM16 quantization true peak stays strictly <= limiter_threshold_db
            limited = (limited * (ceil_lin * 0.992 / tp_lin)).astype(np.float32)

    final_lufs = target_lufs
    if limited.shape[1] > int(sr * 0.45):
        measured = float(meter.integrated_loudness(limited.T.astype(np.float64)))
        if np.isfinite(measured):
            final_lufs = round(measured, 2)
    return limited, final_lufs


def run_auto_mix_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run full automated mixing and mastering pipeline."""
    vocal_path = Path(str(payload["vocal_path"])).expanduser().resolve()
    if not vocal_path.is_file():
        raise FileNotFoundError(f"人声干声文件不存在: {vocal_path}")
    inst_raw = str(payload.get("instrumental_path") or "").strip()
    inst_path = Path(inst_raw).expanduser().resolve() if inst_raw else None
    if inst_path is not None and not inst_path.is_file():
        raise FileNotFoundError(f"伴奏文件不存在: {inst_path}")

    output_path = Path(
        str(payload.get("output_path") or (Path(payload.get("work_dir", ".")) / "final_master.wav"))
    ).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    t_vocal = float(payload.get("transpose_vocal_semitones") or 0.0)
    t_inst = float(payload.get("transpose_inst_semitones") or 0.0)
    preset = str(payload.get("loudness_preset") or "streaming")
    target_lufs = float(payload.get("target_lufs") or LOUDNESS_PRESETS.get(preset, -14.0))
    harmony_mode = str(payload.get("harmony_mode") or "auto")
    reverb_wet = float(payload.get("reverb_wet", 0.18))
    vocal_gain_db = float(payload.get("vocal_gain_db", 0.0))
    inst_gain_db = float(payload.get("inst_gain_db", 0.0))
    ir_path = str(payload.get("ir_path") or "")

    if progress_cb:
        progress_cb("mix_load", 15.0, "加载 48kHz 人声" + ("与伴奏轨..." if inst_path else "（纯人声棚级精修模式）..."), "info")
    vocal = _load_stereo_48k(vocal_path, TARGET_SR)
    inst: np.ndarray | None = None
    if inst_path is not None:
        inst = _load_stereo_48k(inst_path, TARGET_SR)
        if abs(t_inst) > 1e-4:
            if progress_cb:
                progress_cb("mix_pitch_shift", 30.0, f"伴奏无损移调 ({t_inst:+.1f} 半音)...", "info")
            inst = pitch_shift_audio(inst, TARGET_SR, t_inst)

    if progress_cb:
        progress_cb("mix_vocal_fx", 55.0, "应用棚级人声效果器链（高通/去齿音/EQ/双级压缩/板式混响）...", "info")
    vocal_fx = apply_vocal_chain(vocal, TARGET_SR, reverb_wet=reverb_wet, ir_path=ir_path)
    vocal_fx = vocal_fx * _db_to_gain(vocal_gain_db)
    if inst is not None:
        inst = inst * _db_to_gain(inst_gain_db)

    # Smart backing harmony mix-in
    harm_path_raw = str(payload.get("backing_harmonies_path") or "").strip()
    is_cross_gender = abs(t_vocal - t_inst) >= 6.0
    harmony_applied = False
    harm_audio: np.ndarray | None = None
    if harm_path_raw and Path(harm_path_raw).expanduser().is_file():
        should_mix_harm = (harmony_mode == "keep") or (harmony_mode == "auto" and not is_cross_gender)
        if should_mix_harm:
            if progress_cb:
                progress_cb("mix_harmony", 70.0, "按 -5dB 混回原曲和声轨...", "info")
            harm_audio = _load_stereo_48k(Path(harm_path_raw).expanduser().resolve(), TARGET_SR)
            if abs(t_inst) > 1e-4:
                harm_audio = pitch_shift_audio(harm_audio, TARGET_SR, t_inst)
            harm_audio = harm_audio * _db_to_gain(-5.0)
            harmony_applied = True

    # Align lengths and sum stems
    tracks = ([inst] if inst is not None else []) + [vocal_fx] + ([harm_audio] if harm_audio is not None else [])
    max_len = max(t.shape[1] for t in tracks)
    mix = np.zeros((2, max_len), dtype=np.float32)
    for t in tracks:
        mix[:, : t.shape[1]] += t

    if progress_cb:
        progress_cb("mix_master", 88.0, f"母带响度标准化 ({target_lufs:.1f} LUFS) 与真峰值限制...", "info")
    master, measured_lufs = master_bus_normalize(mix, TARGET_SR, target_lufs=target_lufs, limiter_threshold_db=-1.0)

    sf.write(str(output_path), master.T, TARGET_SR, subtype="PCM_16")
    peak_dbfs = round(20.0 * float(np.log10(float(np.max(np.abs(master))) + 1e-12)), 2)

    # Q08: Disk readback true-peak verification (records tool + measured dBTP; never substitutes dBFS)
    from vca_candidate import measure_true_peak_dbtp

    tp_readback = measure_true_peak_dbtp(output_path, target_dbtp=-1.0)

    if progress_cb:
        tp_note = (
            f"{tp_readback['true_peak_dbtp']:.2f} dBTP ({tp_readback['tool']})"
            if tp_readback.get("verified") and tp_readback.get("true_peak_dbtp") is not None
            else str(tp_readback.get("status") or "未验证")
        )
        progress_cb("mix_done", 100.0, f"混音母带完成 ({measured_lufs:.1f} LUFS, Peak {peak_dbfs:.2f} dBFS, TP {tp_note})", "info")

    return {
        "output_path": str(output_path),
        "sample_rate": TARGET_SR,
        "duration_sec": round(master.shape[1] / TARGET_SR, 3),
        "target_lufs": target_lufs,
        "measured_lufs": measured_lufs,
        "peak_dbfs": peak_dbfs,
        "true_peak_readback": tp_readback,
        "is_cross_gender": is_cross_gender,
        "harmony_mixed": harmony_applied,
        "transpose_inst_semitones": t_inst,
    }
