"""M1-01 & M1-02 regression tests: F0 timeline alignment, unvoiced protection, and SoulX melody control."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from worker.pipelines.soulx_bridge import (
    build_soulx_segment_meta,
    compute_target_f0_frame_count,
    load_soulx_audio_config,
    resample_f0_to_timeline,
    run_soulx_batch_subprocess,
)
from worker.pipelines.svs_render import run_svs_render_pipeline


def test_m1_01_four_sec_glide_with_1200ms_unvoiced_prefix_and_20ms_hop() -> None:
    """Acceptance test from 03 & M1-01: 4.0s glide (220->440Hz) with 1.20s unvoiced region -> 200 frames at 20ms."""
    # 4.0s at 10ms hop = 400 source frames
    src_hop = 0.01
    n_src = 400
    t_src = np.arange(n_src, dtype=np.float64) * src_hop
    # Log-linear glide 220 Hz -> 440 Hz across 4.0s, with [0.00s, 1.20s) unvoiced (0 Hz)
    f0_src = 220.0 * (2.0 ** (t_src / 4.0))
    f0_src[t_src < 1.20] = 0.0

    out = resample_f0_to_timeline(
        f0_src,
        src_hop_sec=src_hop,
        phrase_start_sec=0.0,
        phrase_end_sec=4.0,
        sample_rate=24000,
        hop_size=480,  # 20 ms
    )
    assert len(out) == 200
    # Unvoiced prefix strictly 0.0 up to 1.20s (frame index 60 -> t = 1.20s)
    assert np.all(out[:60] == 0.0)
    assert out[60] > 0.0
    # Final frame (j=199 -> t=3.98s) should be ~438.48 Hz (NOT 311 Hz from naive truncation!)
    assert 436.0 <= float(out[-1]) <= 441.0


def test_m1_01_non_integer_frames_all_silence_different_hops_and_pads() -> None:
    """Verify non-integer durations, all-silence, non-20ms hop sizes, head/tail pads, and start offset."""
    # 1. All-silence input -> strictly all zeros
    sil = np.zeros(150, dtype=np.float32)
    out_sil = resample_f0_to_timeline(
        sil,
        src_hop_sec=0.01,
        phrase_start_sec=0.0,
        phrase_end_sec=1.5,
        sample_rate=24000,
        hop_size=480,
    )
    assert len(out_sil) == 75
    assert np.all(out_sil == 0.0)

    # 2. Non-integer phrase duration (1.235s) with head_pad=0.15s & tail_pad=0.25s and hop=320 @ 16000Hz (20ms)
    # Also test non-zero phrase_start_sec=5.0 and src_start_offset_sec=2.0
    src_hop = 0.01
    # Cover [2.0s, 8.0s) = 600 frames
    f0_slice = np.full(600, 300.0, dtype=np.float32)
    # Breath gap inside phrase at absolute [5.50s, 5.70s) -> relative index [350, 370)
    f0_slice[350:370] = 0.0

    # Custom config: 44100 Hz / hop 512 (~11.61ms)
    sr, hop = 44100, 512
    durations = [0.15, 1.235, 0.25]
    n_target = compute_target_f0_frame_count(durations, sample_rate=sr, hop_size=hop)
    out_pad = resample_f0_to_timeline(
        f0_slice,
        src_hop_sec=src_hop,
        phrase_start_sec=5.0,
        phrase_end_sec=6.235,
        sample_rate=sr,
        hop_size=hop,
        target_frames=n_target,
        head_pad_sec=0.15,
        tail_pad_sec=0.25,
        src_start_offset_sec=2.0,
        semitone_shift=2.0,
    )
    assert len(out_pad) == n_target
    t_hop = hop / sr
    # Head pad (< 0.15s) strictly 0.0
    head_frames = int(0.14 / t_hop)
    assert np.all(out_pad[:head_frames] == 0.0)
    # Tail pad (>= 0.15 + 1.235 = 1.385s) strictly 0.0
    tail_start = int(np.ceil(1.40 / t_hop))
    assert np.all(out_pad[tail_start:] == 0.0)
    # Breath gap inside phrase (local 0.52..0.68 -> out time 0.67..0.83) strictly 0.0 (no cross-breath interpolation!)
    gap_s = int(np.ceil(0.68 / t_hop))
    gap_e = int(np.floor(0.82 / t_hop))
    assert np.all(out_pad[gap_s:gap_e] == 0.0)
    # Voiced region shifted by +2 semitones from 300 Hz -> ~336.74 Hz
    expected_hz = 300.0 * (2.0 ** (2.0 / 12.0))
    voiced_vals = out_pad[out_pad > 0.0]
    assert voiced_vals.size > 20
    assert np.allclose(voiced_vals, expected_hz, rtol=0.01)


def test_m1_02_build_melody_meta_reads_config_validates_f0_and_shifts_once(tmp_path: Path) -> None:
    """Verify config.yaml reading, melody meta assembly, frame count validation, and missing-F0 error."""
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("audio:\n  sample_rate: 24000\n  hop_size: 480\n", encoding="utf-8")
    assert load_soulx_audio_config(cfg_path) == (24000, 480)

    valid_phones = {"<SP>", "<UNK>", "zh_wan3", "zh_feng1"}
    phrase = {
        "id": "phr_m1",
        "start": 1.0,
        "end": 2.0,
        "notes": [
            {"start": 1.0, "end": 1.5, "midi": 60, "char": "晚", "type": "lyric"},
            {"start": 1.5, "end": 2.0, "midi": 64, "char": "风", "type": "lyric"},
        ],
    }

    # Build 3s 10ms F0: 0..1.2s = 0 (unvoiced), 1.2..2.0s = 220 Hz
    hz = [0.0] * 300
    for i in range(120, 200):
        hz[i] = 220.0
    f0_ref = {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": hz}

    built = build_soulx_segment_meta(
        phrase,
        valid_phones,
        transpose_semitones=12,  # +12 semitones (k + o)
        head_pad_sec=0.15,
        tail_pad_sec=0.25,
        control_mode="melody",
        f0_reference=f0_ref,
        sample_rate=24000,
        hop_size=480,
    )
    assert built is not None
    meta, exact_dur = built
    assert abs(exact_dur - 1.0) < 1e-6
    f0_tokens = meta["f0"].split()
    assert len(f0_tokens) == meta["expected_f0_frames"]
    # Expected total duration = 0.15 + 1.0 + 0.25 = 1.40s -> 70 frames at 20ms
    assert len(f0_tokens) == 70
    vals = np.array([float(x) for x in f0_tokens], dtype=np.float32)
    # Unvoiced head pad + first 0.20s of phrase remain strictly 0
    assert np.all(vals[:17] == 0.0)
    # Voiced part shifted +12 semitones: 220 -> 440 Hz
    voiced = vals[vals > 0.0]
    assert voiced.size > 20
    assert np.allclose(voiced, 440.0, rtol=0.01)

    # Missing f0_reference must raise clear ValueError
    with pytest.raises(ValueError, match="f0_reference|melody"):
        build_soulx_segment_meta(
            phrase,
            valid_phones,
            control_mode="melody",
            f0_reference=None,
        )


def test_m1_02_subprocess_melody_bridge_and_single_transpose_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise real subprocess bridge with a stub SoulX repo to verify control='melody', frame guard, and k+o / -o."""
    repo = tmp_path / "SoulX-Singer"
    (repo / "cli").mkdir(parents=True)
    (repo / "soulxsinger" / "utils" / "phoneme").mkdir(parents=True)
    (repo / "example" / "audio").mkdir(parents=True)
    model_dir = tmp_path / "models" / "soulx_singer"
    model_dir.mkdir(parents=True)

    (repo / "soulxsinger" / "utils" / "phoneme" / "phone_set.json").write_text(
        json.dumps(["<SP>", "<UNK>", "zh_wan3", "zh_feng1"]), encoding="utf-8"
    )
    (model_dir / "model.pt").write_bytes(b"stub")
    (model_dir / "config.yaml").write_text(
        "audio:\n  sample_rate: 24000\n  hop_size: 480\ninfer:\n  n_steps: 4\n  cfg: 2.0\n",
        encoding="utf-8",
    )
    # Prompt wav + json
    sr = 24000
    sf.write(str(repo / "example" / "audio" / "zh_prompt.wav"), np.zeros(sr, dtype=np.float32), sr)
    (repo / "example" / "audio" / "zh_prompt.json").write_text(json.dumps([{"f0": "220 220"}]), encoding="utf-8")

    # Stub SoulX modules recording received control & f0
    record_file = tmp_path / "soulx_calls.json"
    (repo / "soulxsinger" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "soulxsinger" / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "soulxsinger" / "utils" / "file_utils.py").write_text(
        "import yaml\n"
        "class _Obj(dict):\n"
        "    def __getattr__(self, k): v = self[k]; return _Obj(v) if isinstance(v, dict) else v\n"
        "def load_config(p):\n"
        "    return _Obj(yaml.safe_load(open(p, encoding='utf-8')))\n",
        encoding="utf-8",
    )
    (repo / "soulxsinger" / "utils" / "data_processor.py").write_text(
        "import numpy as np\n"
        "class DataProcessor:\n"
        "    def __init__(self, hop_size, sample_rate, phoneset_path, device='cpu'):\n"
        "        self.hop_size = hop_size; self.sr = sample_rate\n"
        "    def process(self, meta, wav_path):\n"
        "        f0_vals = [float(x) for x in str(meta.get('f0', '220')).split()] if meta.get('f0') else []\n"
        "        return {'meta': meta, 'f0': np.array(f0_vals, dtype=np.float32)}\n",
        encoding="utf-8",
    )
    (repo / "cli" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "cli" / "inference.py").write_text(
        "import json, torch, numpy as np\n"
        f"RECORD = {str(record_file)!r}\n"
        "class _StubModel:\n"
        "    def infer(self, batch, auto_shift=False, pitch_shift=0, n_steps=4, cfg=2.0, control='score', use_fp16=False):\n"
        "        tgt = batch['target']\n"
        "        f0 = tgt['f0']\n"
        "        recs = []\n"
        "        try: recs = json.loads(open(RECORD, encoding='utf-8').read())\n"
        "        except Exception: pass\n"
        "        recs.append({'control': control, 'f0_len': int(len(f0)), 'f0_max': float(np.max(f0)) if len(f0) else 0.0, 'note_pitch': tgt['meta']['note_pitch']})\n"
        "        open(RECORD, 'w', encoding='utf-8').write(json.dumps(recs))\n"
        "        # Generate tone at median voiced F0 so we can inspect shift\n"
        "        voiced = f0[f0 > 0]\n"
        "        hz = float(np.median(voiced)) if len(voiced) else 261.63\n"
        "        dur_s = sum(float(x) for x in tgt['meta']['duration'].split())\n"
        "        t = np.arange(int(round(dur_s * 24000)), dtype=np.float32) / 24000.0\n"
        "        wav = 0.4 * np.sin(2.0 * np.pi * hz * t)\n"
        "        return torch.from_numpy(wav.astype(np.float32))\n"
        "def build_model(model_path, cfg, device='cpu', use_fp16=False):\n"
        "    return _StubModel()\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("VCA_SOULX_REPO", str(repo))
    monkeypatch.setenv("VCA_SOULX_MODEL_DIR", str(model_dir))
    monkeypatch.delenv("VCA_DISABLE_SOULX", raising=False)

    # Phrase at low male register (MIDI 48 -> 130.81 Hz) with target transpose k = -2 -> target MIDI 46 (< 57)
    # Comfort octave shift o = +12 -> SoulX sings at k + o = +10 semitones (MIDI 58 -> ~233.08 Hz)
    # Then RVC/output restores -o = -12 -> final pitch = MIDI 46 (~116.54 Hz), i.e., shifted by k=-2 ONCE!
    f0_hz = [130.81] * 200
    score = {
        "version": 1,
        "bpm": 120.0,
        "transpose_vocal_semitones": -2,
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": f0_hz},
        "phrases": [
            {
                "id": "phr_001",
                "index": 0,
                "start": 0.0,
                "end": 1.0,
                "orig_lyrics": "晚风",
                "new_lyrics": "晚风",
                "action": "resing_f0",
                "dirty": True,
                "notes": [
                    {"id": "n1", "start": 0.0, "end": 0.5, "midi": 48, "char": "晚", "type": "lyric"},
                    {"id": "n2", "start": 0.5, "end": 1.0, "midi": 48, "char": "风", "type": "lyric"},
                ],
            }
        ],
    }

    res = run_svs_render_pipeline(
        {
            "score": score,
            "cache_dir": str(tmp_path / "cache"),
            "output_vocal_path": str(tmp_path / "out.wav"),
            "candidate_only": True,
            "model_id": "mdl_m1",
            "device": "cpu",
        }
    )
    assert "soulx_singer_melody" in res["svs_backends"]
    assert res["candidate_manifest"]["phr_001"]["action"] == "resing_f0"

    calls = json.loads(record_file.read_text(encoding="utf-8"))
    assert len(calls) == 1
    assert calls[0]["control"] == "melody"
    assert calls[0]["f0_len"] == 70  # (0.15 + 1.0 + 0.25) / 0.02
    # SoulX received F0 shifted by k + o = -2 + 12 = +10 semitones: 130.81 * 2^(10/12) ≈ 233.08 Hz
    expected_soulx_hz = 130.81 * (2.0 ** (10.0 / 12.0))
    assert abs(calls[0]["f0_max"] - expected_soulx_hz) < 3.0


def test_m1_02_missing_f0_preserves_a_with_fallback_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When fallback_to_keep_direct_on_error=True, missing F0 records skipped_reasons and preserves master A."""
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    sr = 48000
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    ref_wav = tmp_path / "lead_dry.wav"
    sf.write(str(ref_wav), (0.25 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32), sr)
    master_a = tmp_path / "master_a.wav"
    sf.write(str(master_a), (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32), sr)
    orig_bytes = master_a.read_bytes()

    score = {
        "version": 1,
        "bpm": 120.0,
        "transpose_vocal_semitones": 0,
        "phrases": [
            {
                "id": "phr_001",
                "start": 0.0,
                "end": 1.0,
                "orig_lyrics": "晚风",
                "new_lyrics": "晚风",
                "action": "resing_f0",
                "dirty": True,
                "notes": [
                    {"id": "n1", "start": 0.0, "end": 0.5, "midi": 64, "char": "晚", "type": "lyric"},
                    {"id": "n2", "start": 0.5, "end": 1.0, "midi": 67, "char": "风", "type": "lyric"},
                ],
            }
        ],
    }

    res = run_svs_render_pipeline(
        {
            "score": score,
            "phrase_ids": ["phr_001"],
            "candidate_only": True,
            "fallback_to_keep_direct_on_error": True,
            "cache_dir": str(tmp_path / "cache"),
            "output_vocal_path": str(master_a),
            "reference_vocal_path": str(ref_wav),
            "model_id": "mdl_1",
        }
    )
    assert "phr_001" in res["skipped_reasons"]
    assert "F0" in res["skipped_reasons"]["phr_001"]
    assert master_a.read_bytes() == orig_bytes
