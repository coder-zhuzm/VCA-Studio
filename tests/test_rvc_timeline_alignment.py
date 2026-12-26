"""Source-index tests. Signals are timestamps, isolated synthetic tones, and silence."""
from __future__ import annotations

import numpy as np
import pytest
from worker.pipelines.rvc_core.timeline import align_conditioning, finish_synthesis, protect_blend, TimelineError

GEOMETRY = dict(stride_samples=320, receptive_field_samples=400)


def align(x, y, f0, samples, sr, protect=.33):
    return align_conditioning(x, y, f0, source_samples=samples, source_sr=sr, protect=protect,
                              feature_backend="contentvec_cpu", f0_backend="rmvpe_cpu", feature_info=GEOMETRY)


@pytest.mark.parametrize("protect", [0., .33, .5])
@pytest.mark.parametrize("rate", [0., .7, 1.])
def test_tagged_conditioning_preserves_positions_uv_and_gain(protect, rate):
    # Musical labels vary by time; retrieval is not allowed to move their timestamps.
    n16 = 482557  # crosses 30 s extraction boundary and partial final tick
    n50 = (n16 - 400) // 320 + 1
    base = np.broadcast_to(np.arange(n50, dtype="f")[:, None], (n50, 768))
    blend = base + np.float32(rate * 5)
    f0 = np.arange(n16 // 160 + 1, dtype="f") * .05 + 180  # pitch ramp
    f0[70:75] = 0.
    f0[111:222] = 440.
    f0[1200:3003] = 0.  # unvoiced across block edge, then short final attack
    aligned, pitch, tr = align(base, blend, f0, n16, 16000, protect)
    k = np.arange((n16 + 159) // 160)
    row = np.minimum(k // 2, n50-1)
    scale = np.where(f0[k] < 1, protect, 1.) if protect < .499 else 1.
    np.testing.assert_allclose(aligned[:, 0], row + scale * rate * 5., atol=.0002)
    np.testing.assert_array_equal(pitch, f0[k])
    assert tr["boundary_feature_frames_extended_100"] <= 3
    y = np.repeat(np.where(pitch > 0, .4, 0).astype("f"), 400)
    decoded = finish_synthesis(y, 40000, tr)
    assert len(decoded) == n16 and decoded[-1] > .1
    assert np.max(np.abs(decoded[1202*160:2999*160])) == 0


def test_mismatches_error_even_when_protect_disabled():
    n16 = 16000
    x = np.ones((49, 768), np.float32)
    p = np.ones(101, np.float32)
    for a, b, f in [(x[:-1], x[:-1], p), (x, x[:-1], p), (x, x, p[:-8])]:
        with pytest.raises(TimelineError):
            align(a, b, f, n16, 16000, .5)
    with pytest.raises(TimelineError):
        protect_blend(x, x, p, .5)
    *_, tr = align(x, x, p, n16, 16000)
    for bad in (38000, 40100):
        with pytest.raises(TimelineError):
            finish_synthesis(np.zeros(bad, dtype="f"), 40000, tr)


@pytest.mark.parametrize("sr", [16000, 32000, 40000, 44100, 48000])
def test_last_partial_tick_not_silence_padded(sr):
    length = sr + 1
    n16 = (length*16000 + sr-1) // sr
    x = np.ones(((n16-400)//320+1, 768), dtype="f")
    f = np.full(1+n16//160, 320, dtype="f")
    _, _, tr = align(x, x, f, length, sr)
    out = finish_synthesis(np.ones(101*400, dtype="f"), 40000, tr)
    assert len(out) == length
    assert out[-1] > .5
    assert 0 <= tr["tail_crop_samples"] < sr//100


def test_rmvpe_real_centered_mel_decode_3000_boundary():
    """Use real RMVPE framing, pad/trimming, decoding. Synthetic pointwise salience
    isolates stitching from recurrent context; this does NOT validate vocal pitch quality."""
    import torch
    from worker.pipelines.rvc_core.rmvpe_model import RMVPEInference, MelSpectrogram, N_CLASS
    runner = object.__new__(RMVPEInference)
    runner.device, runner.is_half = "cpu", False
    runner.mel_extractor = MelSpectrogram()
    runner.cents_mapping = np.pad(np.arange(N_CLASS, dtype=np.float32) * 20 + 1997.3794, (4,4))

    def head(mel):
        h = torch.zeros((1,mel.shape[-1],N_CLASS))
        h[0,:,120] = (mel.amax(dim=1)[0] > -8.).float()
        return h
    runner.model = head
    wav = np.zeros(160 * 3020 + 1, dtype="f")
    t = np.arange(len(wav[160*2997:160*3003])) / 16000.
    wav[160*2997:160*3003] = np.sin(2*np.pi*440*t)
    whole = runner._decode(runner._mel2hidden(runner.mel_extractor(torch.from_numpy(wav)[None]))[0])
    chunked = runner.infer_from_audio(wav)
    np.testing.assert_array_equal(chunked, whole)
    assert len(chunked) == 3021 and chunked[3000] > 0
    assert not np.any(chunked[:2980]) and not np.any(chunked[3010:])


def test_direct_pipeline_rejects_missing_vocoder_samples_even_when_fallback_allowed(tmp_path, monkeypatch):
    import torch
    import soundfile as sf
    from worker.pipelines.rvc_core import infer
    length = 44101
    inp, out, model = (tmp_path / p for p in ("in.wav","out.wav","s.pth"))
    sf.write(inp, np.ones(length, dtype="f")*.01, 44100)
    torch.save({"weight":{}}, model)
    def feat(audio, sr, *, timeline_meta, **_):
        timeline_meta.update(GEOMETRY)
        n16 = (len(audio)*16000 + sr-1) // sr
        return np.ones(((n16-400)//320+1,768), dtype="f"), "contentvec_cpu"
    monkeypatch.setattr(infer, "extract_768_features", feat)
    monkeypatch.setattr(infer, "extract_f0_rmvpe", lambda a,sr,**_: (np.full(101,320,dtype="f"), "rmvpe_cpu"))
    def synth(_ckpt, x, f, **_):
        assert x.shape[0] == len(f) == 101
        return np.ones(len(f)*400, dtype="f") * .2, 40000, 0.
    monkeypatch.setattr(infer, "_synthesize_with_rvc_v2_net", synth)
    payload = dict(input_path=str(inp),output_path=str(out),checkpoint_path=str(model),
                   sample_rate=48000, rms_mix_rate=1., protect=.5, device="cpu")
    result = infer.run_rvc_infer_pipeline(payload)
    wav, sr = sf.read(out)
    assert sr == 48000 and len(wav) == 48002 and wav[-1] > .1
    assert result["timeline"]["raw_feature_frames_50"] == 49
    assert result["timeline"]["input_samples"] == length
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "1")
    monkeypatch.setattr(infer, "_synthesize_with_rvc_v2_net", lambda *a, **kw: (np.ones(39000),40000,0.))
    with pytest.raises(TimelineError):
        infer.run_rvc_infer_pipeline(payload)


def test_scripted_centered_endpoints_preserve_compatibility_and_reject_unverified_long_inputs():
    for length in (16000, 16000 * 40):
        n50 = length // 320 + 1
        x = np.ones((n50, 768), dtype="f")
        f = np.ones(1 + length // 160, dtype="f")
        meta = {"script_grid": ("single_forward" if length == 16000 else "measured_50hz"),
                "input_samples_16k": length, "expected_frames": n50}
        args = dict(source_samples=length, source_sr=16000, protect=.5, feature_backend="contentvec_torchscript",
                    f0_backend="rmvpe_cpu")
        out, pitch, _ = align_conditioning(x, x, f, **args, feature_info=meta)
        assert len(out) == len(pitch) == length // 160
        if length > 480000:
            with pytest.raises(TimelineError):
                align_conditioning(x, x, f, **args)
