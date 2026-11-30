"""Phase 1 regression tests: D-drive storage, fail-fast (B-04), pth validation (B-09),
partial preview isolation (B-02), and ACE MIDI roundtrip + bundle export (B-03).
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from app import config
from app.server import create_app
from app.services.midi_io import (
    export_ace_bridge_bundle,
    export_score_to_midi,
    import_midi_to_score,
)
from worker.pipelines.rvc_core.f0_rmvpe import extract_f0_rmvpe
from worker.pipelines.rvc_core.features import extract_768_features
from worker.pipelines.rvc_core.infer import _validate_rvc_v2_ckpt, run_rvc_infer_pipeline
from worker.pipelines.rvc_core.synthesizer import rvc_v2_config_for_sr
from worker.pipelines.svs_render import run_svs_render_pipeline


def _make_wav(path: Path, dur: float = 0.6, sr: int = 48000, freq: float = 261.63) -> Path:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    wav = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path


def _make_sample_score(transpose_vocal: int = -3, transpose_inst: int = -3) -> dict:
    return {
        "version": 1,
        "bpm": 120.0,
        "detected_key": {"root": "C", "mode": "major", "scale_pitch_classes": [0, 2, 4, 5, 7, 9, 11]},
        "transpose_vocal_semitones": transpose_vocal,
        "transpose_inst_semitones": transpose_inst,
        "f0_reference": {"hop_sec": 0.01, "hz": []},
        "phrases": [
            {
                "id": "phr_001",
                "index": 0,
                "start": 0.0,
                "end": 1.0,
                "orig_lyrics": "你好",
                "new_lyrics": "你好",
                "dirty": True,
                "rendered_wav": "",
                "notes": [
                    {"id": "phr_001_n001", "start": 0.0, "end": 0.5, "midi": 64, "char": "你", "pinyin": "ni", "type": "lyric"},
                    {"id": "phr_001_n002", "start": 0.5, "end": 1.0, "midi": 67, "char": "好", "pinyin": "hao", "type": "lyric"},
                ],
            },
            {
                "id": "phr_002",
                "index": 1,
                "start": 2.0,
                "end": 3.0,
                "orig_lyrics": "世界",
                "new_lyrics": "世界",
                "dirty": True,
                "rendered_wav": "",
                "notes": [
                    {"id": "phr_002_n001", "start": 2.0, "end": 2.5, "midi": 69, "char": "世", "pinyin": "shi", "type": "lyric"},
                    {"id": "phr_002_n002", "start": 2.5, "end": 3.0, "midi": 72, "char": "界", "pinyin": "jie", "type": "lyric"},
                ],
            },
        ],
    }


def test_storage_defaults_to_d_external_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform != "win32" or not Path("D:/").exists():
        pytest.skip("Windows D: drive default check only applies on Windows with D:")
    monkeypatch.delenv("VCA_DATA_DIR", raising=False)
    monkeypatch.delenv("VCA_MODELS_CACHE", raising=False)
    assert config._default_data_dir() == Path("D:/VCA_External/vca_data").resolve()
    assert config._default_models_cache_dir() == Path("D:/VCA_External/models_cache").resolve()


def test_b04_fail_fast_without_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VCA_ALLOW_TEST_FALLBACK", raising=False)
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    audio = np.zeros(16000, dtype=np.float32)

    with pytest.raises(FileNotFoundError, match="RMVPE"):
        extract_f0_rmvpe(audio, 16000, models_cache_dir=str(empty_cache), device="cpu")

    with pytest.raises(FileNotFoundError, match="ContentVec"):
        extract_768_features(audio, 16000, models_cache_dir=str(empty_cache), device="cpu")

    # SVS render must fail fast when SoulX-Singer is not present
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    with pytest.raises(FileNotFoundError, match="SoulX-Singer"):
        run_svs_render_pipeline(
            {
                "score": _make_sample_score(0, 0),
                "cache_dir": str(tmp_path / "caches"),
                "output_vocal_path": str(tmp_path / "out.wav"),
                "models_cache_dir": str(empty_cache),
                "device": "cpu",
            }
        )


def test_b09_pth_import_validation_and_32k_hop(tmp_path: Path) -> None:
    # 1. Verify _validate_rvc_v2_ckpt hop_length for 32k/40k/48k
    for sr, expected_hop in [(32000, 320), (40000, 400), (48000, 480)]:
        cfg = rvc_v2_config_for_sr(sr)
        ckpt = {
            "weight": {"enc_p.emb_phone.weight": torch.zeros((192, 768))},
            "config": cfg["model_config"],
            "sr": cfg["sr_tag"],
            "f0": 1,
            "version": "v2",
        }
        _, _, model_sr, hop = _validate_rvc_v2_ckpt(ckpt)
        assert model_sr == sr
        assert hop == expected_hop

    # 2. Verify API rejects v1 / corrupt .pth and auto-detects 32k sr on valid v2 .pth
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    # Corrupt file -> 400
    r_bad = client.post(
        "/api/models/import_files",
        data={"name": "bad_model", "sample_rate": "48000"},
        files={"checkpoint": ("bad.pth", b"not-a-pytorch-file", "application/octet-stream")},
    )
    assert r_bad.status_code == 400

    # RVC v1 (256-dim) -> 400
    buf_v1 = io.BytesIO()
    torch.save(
        {"weight": {"enc_p.emb_phone.weight": torch.zeros((192, 256))}, "sr": "40k", "f0": 1, "version": "v1"},
        buf_v1,
    )
    r_v1 = client.post(
        "/api/models/import_files",
        data={"name": "v1_model", "sample_rate": "48000"},
        files={"checkpoint": ("v1.pth", buf_v1.getvalue(), "application/octet-stream")},
    )
    assert r_v1.status_code == 400
    assert "v1" in r_v1.json()["detail"].lower()

    # Valid RVC v2 32k -> 200 with auto-detected sample_rate == 32000
    buf_32k = io.BytesIO()
    torch.save(
        {
            "weight": {"enc_p.emb_phone.weight": torch.zeros((192, 768))},
            "config": rvc_v2_config_for_sr(32000)["model_config"],
            "sr": "32k",
            "f0": 1,
            "version": "v2",
        },
        buf_32k,
    )
    r_ok = client.post(
        "/api/models/import_files",
        data={"name": "valid_32k", "sample_rate": "48000"},
        files={"checkpoint": ("v2_32k.pth", buf_32k.getvalue(), "application/octet-stream")},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["model"]["sample_rate"] == 32000


def test_b02_partial_preview_does_not_overwrite_master_vocal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    master_vocal = _make_wav(tmp_path / "rendered_lead_vocal.wav", dur=0.5, freq=440.0)
    orig_bytes = master_vocal.read_bytes()
    score = _make_sample_score(0, 0)

    # Render ONLY phr_001 while phr_002 has no cache -> partial preview
    res_partial = run_svs_render_pipeline(
        {
            "score": score,
            "phrase_ids": ["phr_001"],
            "cache_dir": str(tmp_path / "phrase_caches"),
            "output_vocal_path": str(master_vocal),
            "models_cache_dir": str(tmp_path / "empty_cache"),
            "device": "cpu",
        }
    )
    assert res_partial["is_partial_preview"] is True
    assert res_partial["output_vocal_path"] == ""
    assert master_vocal.read_bytes() == orig_bytes
    assert Path(res_partial["score"]["phrases"][0]["rendered_wav"]).is_file()

    # Full render -> overwrites master_vocal
    res_full = run_svs_render_pipeline(
        {
            "score": res_partial["score"],
            "phrase_ids": None,
            "cache_dir": str(tmp_path / "phrase_caches"),
            "output_vocal_path": str(master_vocal),
            "models_cache_dir": str(tmp_path / "empty_cache"),
            "device": "cpu",
        }
    )
    assert res_full["is_partial_preview"] is False
    assert Path(res_full["output_vocal_path"]) == master_vocal.resolve()
    assert master_vocal.read_bytes() != orig_bytes


def test_b03_ace_midi_no_double_transpose_and_bundle_export(tmp_path: Path) -> None:
    score = _make_sample_score(transpose_vocal=-3, transpose_inst=-2)
    midi_path = export_score_to_midi(score, tmp_path / "out.mid")

    # Case 1: Roundtrip with VCA_BAKED_TRANSPOSE intact -> notes restored to 64/67, transpose stays -3
    imported_intact = import_midi_to_score(midi_path, base_score=score)
    n0 = imported_intact["phrases"][0]["notes"][0]
    assert n0["midi"] == 64
    assert imported_intact["transpose_vocal_semitones"] == -3
    assert n0["midi"] + imported_intact["transpose_vocal_semitones"] == 61

    # Case 2: ACE Studio strips text meta events -> notes stay 61/64, transpose reset to 0 (no double shift!)
    mid = mido.MidiFile(str(midi_path))
    for tr in mid.tracks:
        tr[:] = [msg for msg in tr if not (msg.is_meta and msg.type == "text")]
    stripped_path = tmp_path / "ace_stripped.mid"
    mid.save(str(stripped_path))

    imported_stripped = import_midi_to_score(stripped_path, base_score=score)
    n0_s = imported_stripped["phrases"][0]["notes"][0]
    assert n0_s["midi"] == 61
    assert imported_stripped["transpose_vocal_semitones"] == 0
    assert n0_s["midi"] + imported_stripped["transpose_vocal_semitones"] == 61

    # Case 3: Bundle export includes .mid + transposed instrumental WAV in ZIP
    inst_wav = _make_wav(tmp_path / "instrumental.wav", dur=0.5, freq=220.0)
    bundle = export_ace_bridge_bundle(
        _make_sample_score(transpose_vocal=-3, transpose_inst=0),
        ace_dir=tmp_path / "ace_bridge",
        project_id="prj_test",
        instrumental_path=inst_wav,
    )
    assert Path(bundle["midi_path"]).is_file()
    assert Path(bundle["inst_path"]).is_file()
    with zipfile.ZipFile(bundle["bundle_zip_path"], "r") as zf:
        names = set(zf.namelist())
        assert "prj_test_ace.mid" in names
        assert "prj_test_inst_0st.wav" in names
