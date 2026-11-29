"""Basic monophonic pitch tracking -> coarse MIDI notes.

MVP for "Vocal to MIDI & Lyrics" (阶段 6). Normalizes the input to mono 16k via
ffmpeg, then runs autocorrelation-based fundamental estimation frame by frame
and merges stable pitch regions into notes. Uses numpy (vectorized FFT
autocorrelation) when available; the dependency-free fallback is limited to
short audio because pure-Python autocorrelation is O(frames × lags × frame).
Swap in RMVPE/CREPE/Basic Pitch later without changing the `analyze` contract.
"""

from __future__ import annotations

import array
import math
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import config

try:
    import numpy as _np
except ImportError:  # pragma: no cover - environment dependent
    _np = None

# 纯 Python 回退实现太慢，超过该时长直接拒绝，避免任务占用 worker 数十分钟。
_PURE_PYTHON_MAX_SECONDS = 60.0


class PitchAnalyzer:
    def __init__(self, ffmpeg_path: str = "") -> None:
        self._ffmpeg = str(ffmpeg_path or "").strip() or (shutil.which("ffmpeg") or "ffmpeg")

    def analyze(self, wav_path: str, log_path: str = "") -> dict[str, Any]:
        wav = Path(wav_path)
        if not wav.is_file():
            return {"ok": False, "error": "音高解析缺少输入音频。"}
        with tempfile.TemporaryDirectory() as tmp:
            mono = Path(tmp) / "mono.wav"
            if not self._normalize(wav, mono, log_path):
                return {"ok": False, "error": "音高解析音频归一化失败。"}
            frames = self._read_mono(mono)
            signal, rate = frames
            if _np is None and len(signal) / rate > _PURE_PYTHON_MAX_SECONDS:
                return {
                    "ok": False,
                    "error": f"当前环境无 numpy，纯 Python 解析仅支持 ≤{int(_PURE_PYTHON_MAX_SECONDS)}s 音频；"
                    "请安装 numpy 或截取片段后再解析。",
                }
            notes = self._track(str(mono), frames)
        return {"ok": True, "notes": notes, "duration": self._duration(notes)}

    def _normalize(self, src: Path, dst: Path, log_path: str) -> bool:
        try:
            with Path(log_path or Path(src).with_suffix(".log")).open("a", encoding="utf-8") as log:
                log.write(f"Pitch: normalize {src} -> {dst}\n")
                result = subprocess.run(
                    [self._ffmpeg, "-y", "-i", str(src), "-ac", "1", "-ar", "16000", "-f", "wav", str(dst)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120,
                    **config.subprocess_no_window(),
                )
            return result.returncode == 0 and dst.is_file()
        except (OSError, subprocess.SubprocessError):
            return False

    @staticmethod
    def _read_mono(path: Path) -> tuple[list[float], int]:
        with wave.open(str(path), "rb") as wav:
            rate = wav.getframerate()
            n = wav.getnframes()
            raw = wav.readframes(n)
        samples = array.array("h")
        samples.frombytes(raw)
        if wav.getnchannels() > 1:
            samples = array.array("h", [sum(samples[i::wav.getnchannels()]) // wav.getnchannels() for i in range(len(samples) // wav.getnchannels())])
        return [s / 32768.0 for s in samples], rate

    def _track(self, path: str, frames: tuple[list[float], int]) -> list[dict[str, Any]]:
        signal, rate = frames
        frame_size = 1024
        hop = 256
        min_lag = max(1, int(rate / 1000))  # up to ~1000 Hz
        max_lag = int(rate / 60)  # down to ~60 Hz
        notes: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        for start in range(0, max(1, len(signal) - frame_size), hop):
            frame = signal[start : start + frame_size]
            freq, confidence = self._pitch(frame, rate, min_lag, max_lag)
            t = start / rate
            if freq is None or confidence < 0.4:
                if current:
                    current["end"] = t
                    notes.append(current)
                    current = None
                continue
            midi = round(69 + 12 * math.log2(freq / 440))
            if current and current["midi"] == midi:
                current["end"] = t + frame_size / rate
            else:
                if current:
                    current["end"] = t
                    notes.append(current)
                current = {"start": t, "end": t + frame_size / rate, "midi": midi, "freq": round(freq, 2)}
        if current:
            notes.append(current)
        return notes

    @staticmethod
    def _pitch(frame: list[float], rate: int, min_lag: int, max_lag: int) -> tuple[float | None, float]:
        if _np is not None:
            return PitchAnalyzer._pitch_np(frame, rate, min_lag, max_lag)
        energy = sum(x * x for x in frame)
        if energy < 1e-4:
            return None, 0.0
        best_lag = 0
        best_corr = 0.0
        for lag in range(min_lag, min(max_lag, len(frame) - 1)):
            corr = sum(frame[i] * frame[i + lag] for i in range(len(frame) - lag))
            corr /= energy
            if corr > best_corr:
                best_corr = corr
                best_lag = lag
        if best_lag == 0:
            return None, 0.0
        return rate / best_lag, best_corr

    @staticmethod
    def _pitch_np(frame: list[float], rate: int, min_lag: int, max_lag: int) -> tuple[float | None, float]:
        """FFT 自相关：O(n log n)，等价于逐 lag 点积。"""
        x = _np.asarray(frame, dtype=_np.float64)
        energy = float(_np.dot(x, x))
        if energy < 1e-4:
            return None, 0.0
        n = len(x)
        size = 1 << (2 * n - 1).bit_length()
        spec = _np.fft.rfft(x, size)
        corr = _np.fft.irfft(spec * _np.conj(spec), size)[:n]
        hi = min(max_lag, n - 1)
        if hi <= min_lag:
            return None, 0.0
        window = corr[min_lag:hi] / energy
        best = int(_np.argmax(window))
        best_corr = float(window[best])
        best_lag = min_lag + best
        if best_lag == 0:
            return None, 0.0
        return rate / best_lag, best_corr

    @staticmethod
    def _duration(notes: list[dict[str, Any]]) -> float:
        if not notes:
            return 0.0
        return round(notes[-1]["end"], 3)


def align_lyrics(lyrics: list[str], notes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Naive uniform alignment: spread lyric lines evenly across the notes span."""
    lines = [line.strip() for line in lyrics if line.strip()]
    if not lines or not notes:
        return []
    start = notes[0]["start"]
    end = notes[-1]["end"]
    span = max(end - start, 0.0)
    per = span / len(lines)
    return [
        {"start": round(start + i * per, 3), "end": round(start + (i + 1) * per, 3), "text": line}
        for i, line in enumerate(lines)
    ]
