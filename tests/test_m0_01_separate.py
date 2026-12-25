"""M0-01 regression tests: stem label parsing, prefix isolation, and recoverable ambiguity errors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from worker.pipelines.separate import (
    run_karaoke_and_dereverb,
    run_separate_pipeline,
)


def _make_tone_wav(path: Path, freq_hz: float, dur_sec: float = 0.5, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    wav = (0.3 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path


def _dominant_freq(path: Path) -> float:
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    spec = np.abs(np.fft.rfft(wav))
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / sr)
    return float(freqs[int(np.argmax(spec))])


def test_m0_01_repro_vocals_all_prefix_reverse_order(tmp_path: Path) -> None:
    """Reproduce original bug: vocals_all_(Instrumental)_model.wav matched 'vocal' in reverse order."""
    vocal_in = _make_tone_wav(tmp_path / "vocals_all.wav", 440.0)

    class ReverseKaraokeSeparator:
        def __init__(self, output_dir: str, output_format: str, model_file_dir: str, **kwargs: Any) -> None:
            self.output_dir = Path(output_dir)
            self.model_name = ""

        def load_model(self, model_filename: str) -> None:
            self.model_name = model_filename

        def separate(self, input_path: str) -> list[str]:
            stem = Path(input_path).stem
            if "karaoke" in self.model_name.lower():
                # Reverse order: Instrumental FIRST, Vocals SECOND, both prefixed with vocals_all_
                p_harm = _make_tone_wav(
                    self.output_dir / f"{stem}_(Instrumental)_mel_band_roformer_karaoke_aufr33_viperx.wav",
                    220.0,
                )
                p_lead = _make_tone_wav(
                    self.output_dir / f"{stem}_(Vocals)_mel_band_roformer_karaoke_aufr33_viperx.wav",
                    660.0,
                )
                return [str(p_harm), str(p_lead)]
            # DeReverb reverse order: Reverb FIRST, NoReverb SECOND
            p_rev = _make_tone_wav(
                self.output_dir / f"{stem}_(Reverb)_dereverb_mel_band_roformer_anvuew.wav",
                180.0,
            )
            p_dry = _make_tone_wav(
                self.output_dir / f"{stem}_(NoReverb)_dereverb_mel_band_roformer_anvuew.wav",
                880.0,
            )
            return [str(p_rev), str(p_dry)]

    out = run_karaoke_and_dereverb(
        vocal_in,
        tmp_path / "stems",
        models_cache_dir=str(tmp_path / "cache"),
        separator_factory=ReverseKaraokeSeparator,
    )
    assert abs(_dominant_freq(Path(out["lead_raw"])) - 660.0) < 10.0
    assert abs(_dominant_freq(Path(out["backing_harmonies"])) - 220.0) < 10.0
    assert abs(_dominant_freq(Path(out["lead_dry"])) - 880.0) < 10.0


def test_m0_01_chinese_filename_mixed_case_and_model_name_noise(tmp_path: Path) -> None:
    """Chinese filename containing 'Vocal' + mixed-case tags + model name containing 'vocal'/'dereverb'."""
    src = _make_tone_wav(tmp_path / "雨后车站_Vocal_原曲测试.wav", 440.0)

    class TrickyNamesSeparator:
        def __init__(self, output_dir: str, output_format: str, model_file_dir: str, **kwargs: Any) -> None:
            self.output_dir = Path(output_dir)
            self.model_name = ""

        def load_model(self, model_filename: str) -> None:
            self.model_name = model_filename

        def separate(self, input_path: str) -> list[str]:
            stem = Path(input_path).stem
            low = self.model_name.lower()
            if "karaoke" in low:
                p_back = _make_tone_wav(self.output_dir / f"{stem}_(INSTRUMENTAL)_vocal_karaoke.wav", 200.0)
                p_lead = _make_tone_wav(self.output_dir / f"{stem}_(VOCALS)_vocal_karaoke.wav", 520.0)
                return [str(p_back), str(p_lead)]
            if "dereverb" in low or "deecho" in low:
                p_wet = _make_tone_wav(self.output_dir / f"{stem}_(Reverb)_UVR-DeEcho-DeReverb.wav", 150.0)
                p_dry = _make_tone_wav(self.output_dir / f"{stem}_(No Reverb)_UVR-DeEcho-DeReverb.wav", 740.0)
                return [str(p_wet), str(p_dry)]
            p_inst = _make_tone_wav(self.output_dir / f"{stem}_(Instrumental)_bs_roformer_vocal_v1.wav", 110.0)
            p_vox = _make_tone_wav(self.output_dir / f"{stem}_(Vocals)_bs_roformer_vocal_v1.wav", 440.0)
            return [str(p_inst), str(p_vox)]

    out = run_separate_pipeline(
        {"input_path": str(src), "output_dir": str(tmp_path / "stems"), "models_cache_dir": str(tmp_path / "cache")},
        separator_factory=TrickyNamesSeparator,
    )
    assert abs(_dominant_freq(Path(out["vocals_all"])) - 440.0) < 10.0
    assert abs(_dominant_freq(Path(out["instrumental"])) - 110.0) < 10.0
    assert abs(_dominant_freq(Path(out["lead_raw"])) - 520.0) < 10.0
    assert abs(_dominant_freq(Path(out["backing_harmonies"])) - 200.0) < 10.0
    assert abs(_dominant_freq(Path(out["lead_dry"])) - 740.0) < 10.0
    assert "stem_diagnostics" in out


def test_m0_01_missing_duplicate_unknown_and_reverb_only_raise_recoverable_error(tmp_path: Path) -> None:
    """Missing stem, duplicate stem role, unknown tags, and DeReverb reverb-only MUST raise StemSelectionError."""
    from worker.pipelines.separate import StemSelectionError

    src = _make_tone_wav(tmp_path / "vocals_all.wav", 440.0)

    def _make_sep_factory(files_spec: list[tuple[str, float]]):
        class _Sep:
            def __init__(self, output_dir: str, output_format: str, model_file_dir: str, **kwargs: Any) -> None:
                self.output_dir = Path(output_dir)

            def load_model(self, model_filename: str) -> None:
                pass

            def separate(self, input_path: str) -> list[str]:
                return [str(_make_tone_wav(self.output_dir / fname, freq)) for fname, freq in files_spec]

        return _Sep

    # 1. Missing backing track (single vocal track only)
    with pytest.raises(StemSelectionError) as ei1:
        run_karaoke_and_dereverb(
            src,
            tmp_path / "out_single",
            separator_factory=_make_sep_factory([("vocals_all_(Vocals)_karaoke.wav", 440.0)]),
        )
    assert ei1.value.recoverable is True
    assert ei1.value.stage == "karaoke"

    # 2. Duplicate role (two Vocals files)
    with pytest.raises(StemSelectionError) as ei2:
        run_karaoke_and_dereverb(
            src,
            tmp_path / "out_dup",
            separator_factory=_make_sep_factory(
                [
                    ("vocals_all_(Vocals)_a.wav", 440.0),
                    ("vocals_all_(Lead)_b.wav", 520.0),
                ]
            ),
        )
    assert ei2.value.recoverable is True

    # 3. Unknown tags
    with pytest.raises(StemSelectionError) as ei3:
        run_separate_pipeline(
            {"input_path": str(src), "output_dir": str(tmp_path / "out_unk")},
            separator_factory=_make_sep_factory(
                [
                    ("vocals_all_(TrackA)_model.wav", 440.0),
                    ("vocals_all_(TrackB)_model.wav", 220.0),
                ]
            ),
        )
    assert ei3.value.recoverable is True
    assert ei3.value.stage == "main"

    # 4. DeReverb returns only Reverb track (no dry track) -> must NOT blindly pick s3_outs[0]
    class ReverbOnlyStage3:
        def __init__(self, output_dir: str, output_format: str, model_file_dir: str, **kwargs: Any) -> None:
            self.output_dir = Path(output_dir)
            self.model_name = ""

        def load_model(self, model_filename: str) -> None:
            self.model_name = model_filename

        def separate(self, input_path: str) -> list[str]:
            if "karaoke" in self.model_name.lower():
                return [
                    str(_make_tone_wav(self.output_dir / "vocals_all_(Vocals)_k.wav", 440.0)),
                    str(_make_tone_wav(self.output_dir / "vocals_all_(Instrumental)_k.wav", 220.0)),
                ]
            return [str(_make_tone_wav(self.output_dir / "lead_raw_(Reverb)_dereverb.wav", 180.0))]

    with pytest.raises(StemSelectionError) as ei4:
        run_karaoke_and_dereverb(
            src,
            tmp_path / "out_rev_only",
            separator_factory=ReverbOnlyStage3,
        )
    assert ei4.value.recoverable is True
    assert ei4.value.stage == "dereverb"


def test_m0_01_separator_metadata_and_manual_override(tmp_path: Path) -> None:
    """Prefer separator stem metadata when exposed; support remembered manual stem_overrides."""
    src = _make_tone_wav(tmp_path / "vocals_all.wav", 440.0)

    class MetadataSeparator:
        def __init__(self, output_dir: str, output_format: str, model_file_dir: str, **kwargs: Any) -> None:
            self.output_dir = Path(output_dir)
            self.model_name = ""
            self.output_stem_map: dict[str, str] = {}

        def load_model(self, model_filename: str) -> None:
            self.model_name = model_filename

        def separate(self, input_path: str) -> list[str]:
            if "karaoke" in self.model_name.lower():
                p_a = _make_tone_wav(self.output_dir / "stem_01.wav", 240.0)
                p_b = _make_tone_wav(self.output_dir / "stem_02.wav", 620.0)
                self.output_stem_map = {str(p_a): "Instrumental", str(p_b): "Vocals"}
                return [str(p_a), str(p_b)]
            if "dereverb" in self.model_name.lower():
                p_a = _make_tone_wav(self.output_dir / "stem_01.wav", 170.0)
                p_b = _make_tone_wav(self.output_dir / "stem_02.wav", 810.0)
                self.output_stem_map = {str(p_a): "Reverb", str(p_b): "No Reverb"}
                return [str(p_a), str(p_b)]
            p_a = _make_tone_wav(self.output_dir / "stem_01.wav", 130.0)
            p_b = _make_tone_wav(self.output_dir / "stem_02.wav", 460.0)
            self.output_stem_map = {str(p_a): "Instrumental", str(p_b): "Vocals"}
            return [str(p_a), str(p_b)]

    out = run_separate_pipeline(
        {"input_path": str(src), "output_dir": str(tmp_path / "stems_meta")},
        separator_factory=MetadataSeparator,
    )
    assert abs(_dominant_freq(Path(out["vocals_all"])) - 460.0) < 10.0
    assert abs(_dominant_freq(Path(out["instrumental"])) - 130.0) < 10.0
    assert abs(_dominant_freq(Path(out["lead_raw"])) - 620.0) < 10.0
    assert abs(_dominant_freq(Path(out["backing_harmonies"])) - 240.0) < 10.0
    assert abs(_dominant_freq(Path(out["lead_dry"])) - 810.0) < 10.0

    # Manual override for ambiguous unknown tags (e.g. TrackA/TrackB remembered per model)
    class AmbiguousSeparator:
        def __init__(self, output_dir: str, output_format: str, model_file_dir: str, **kwargs: Any) -> None:
            self.output_dir = Path(output_dir)
            self.model_name = ""

        def load_model(self, model_filename: str) -> None:
            self.model_name = model_filename

        def separate(self, input_path: str) -> list[str]:
            if "karaoke" in self.model_name.lower():
                return [
                    str(_make_tone_wav(self.output_dir / "x_(SlotB)_k.wav", 210.0)),
                    str(_make_tone_wav(self.output_dir / "x_(SlotA)_k.wav", 630.0)),
                ]
            return [
                str(_make_tone_wav(self.output_dir / "x_(NoReverb)_d.wav", 790.0)),
                str(_make_tone_wav(self.output_dir / "x_(Reverb)_d.wav", 160.0)),
            ]

    out_ov = run_karaoke_and_dereverb(
        src,
        tmp_path / "stems_ov",
        separator_factory=AmbiguousSeparator,
        stem_overrides={
            "karaoke": {"lead": "slota", "backing": "slotb"},
        },
    )
    assert abs(_dominant_freq(Path(out_ov["lead_raw"])) - 630.0) < 10.0
    assert abs(_dominant_freq(Path(out_ov["backing_harmonies"])) - 210.0) < 10.0
    assert abs(_dominant_freq(Path(out_ov["lead_dry"])) - 790.0) < 10.0
