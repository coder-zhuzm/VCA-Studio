"""Offline seam probes: real overlap-add and NSF source, no model assets / music."""
import numpy as np
import pytest
import torch

from worker.pipelines.rvc_core import infer, synthesizer


def _render(monkeypatch, net, f0, sr=40000):
    cfg = synthesizer.rvc_v2_config_for_sr(sr)["model_config"]
    ckpt = {"version": "v2", "config": cfg, "weight": {"fixture": torch.ones(1)}}
    monkeypatch.setattr(synthesizer, "build_rvc_v2_generator", lambda cfg: net)
    feats = np.zeros((len(f0), 768), np.float32)
    feats[:, 0] = np.arange(len(f0))
    return infer._synthesize_with_rvc_v2_net(
        ckpt, feats, f0, device="cpu", use_fp16=False
    )[0]


class _MarkerNet(torch.nn.Module):
    """Emit a unique global sample ramp, including each new chunk's overlap."""
    def __init__(self, hop):
        super().__init__()
        self.hop = hop
        self.calls = []

    def infer(self, phone, lengths, pitch, pitchf, sid, **kw):
        length = int(lengths[0])
        first = int(phone[0, 0, 0])
        self.calls.append((first, length))
        result = torch.arange(length * self.hop, dtype=torch.float32) + first * self.hop
        return result.view(1, 1, -1), None, None


@pytest.mark.parametrize("n,sr", [(4,32000),(1199,40000),(1200,48000),(1201,32000),
                                   (2299,48000),(2300,40000),(2301,40000)])
def test_ola_global_grid_and_short_last_chunk(monkeypatch, n, sr):
    hop = sr // 100
    net = _MarkerNet(hop)
    actual = _render(monkeypatch, net, np.zeros(n, np.float32), sr)
    # The last chunk must contain real tail frames, even when only one is new.
    assert net.calls[-1][0] + net.calls[-1][1] == n
    assert all(s == i*1100 and nf <= 1200 for i, (s, nf) in enumerate(net.calls))
    np.testing.assert_allclose(actual, np.arange(n*hop), atol=0.125, rtol=0)


class _NSFProbe(torch.nn.Module):
    """Expose production SineGen through the real synthesis loop; not a trained decoder."""
    def __init__(self, sr):
        super().__init__()
        self.hop = sr // 100
        self.osc = synthesizer.SineGen(sr, sine_amp=1, noise_std=0)

    def infer(self, phone, lengths, pitch, f0, sid, **kw):
        audio, _, _ = self.osc(f0, self.hop, **kw)
        return audio.transpose(1, 2), None, None


def _rms(v):
    return np.sqrt(np.mean(v.astype(np.float64)**2))


@pytest.mark.parametrize("freq", [220.5, 220.0])
def test_aligned_nsf_excitation_survives_chunk_overlap(monkeypatch, freq):
    # For 220.5 Hz each 11 s step advances by 2425.5 cycles. A chunk-local
    # phase reset inverts adjacent carriers, summing to silence near the midpoint.
    f0 = np.full(2340, freq, dtype=np.float32)
    signal = _render(monkeypatch, _NSFProbe(40000), f0)
    for seam in [11.5, 22.5]:
        i = round(seam*40000)
        assert _rms(signal[i-400:i+400]) > 0.65
    # Compare with an independent continuous carrier rather than only output RMS.
    expected = np.sin((np.arange(len(signal)) + 1) * (2*np.pi*freq/40000))
    np.testing.assert_allclose(signal, expected, atol=0.004, rtol=0)


def test_phase_origin_reaches_real_decoder_without_changing_checkpoint():
    # Short CPU forward through every production layer. Compare its excitation
    # tap, not stochastic, randomly initialized decoder audio or claimed MOS.
    cfg = [5, 4, 4, 4, 8, 1, 1, 3, 0., "1", [3], [[1, 3, 5]],
           [20, 20], 8, [40, 40], 1, 4, 40000]
    net = synthesizer.build_rvc_v2_generator(cfg).eval()
    osc = net.dec.m_source.l_sin_gen
    osc.noise_std = 0
    captured = []
    h = osc.register_forward_hook(lambda m, args, result: captured.append(result[0].clone()))
    try:
        phone = torch.zeros(1, 8, 768)
        args = (phone, torch.tensor([8]), torch.full((1,8),100,dtype=torch.long),
                torch.full((1,8),220.5), torch.tensor([0]))
        for kw in ({}, {"phase_origin_cycles": 0.5}):
            audio, _, _ = net.infer(*args, **kw)
            assert audio.shape == (1, 1, 8*400)
            assert torch.isfinite(audio).all()
    finally:
        h.remove()
    torch.testing.assert_close(captured[1], -captured[0], atol=2e-5, rtol=0)


def test_short_or_invalid_inputs_do_not_silently_zero_pad():
    sr = 40000
    cfg = synthesizer.rvc_v2_config_for_sr(sr)["model_config"]
    ckpt = {"weight": {"fixture": torch.ones(1)}, "config": cfg}
    for n, f0 in [(1,[300]), (9, [200]*8), (8,[200]*7+[np.nan])]:
        with pytest.raises(ValueError):
            infer._synthesize_with_rvc_v2_net(ckpt, np.zeros((n,768),np.float32), np.array(f0),
                                              device="cpu", use_fp16=False)
    cfg[12] = [2,2,2]
    with pytest.raises(ValueError, match="hop"):
        infer._synthesize_with_rvc_v2_net(ckpt, np.zeros((8,768),np.float32),
                                          np.ones(8), device="cpu", use_fp16=False)


def test_short_decoder_output_does_not_turn_into_silent_tail(monkeypatch):
    class Short(_MarkerNet):
        def infer(self, *args, **kw):
            out, _, _ = super().infer(*args, **kw)
            return out[..., :-1], None, None
    with pytest.raises(ValueError, match="expected 1600 mono samples"):
        _render(monkeypatch, Short(400), np.zeros(4,np.float32))


def test_same_glide_after_silent_preroll_with_different_chunk_starts(monkeypatch):
    # Move chunk boundaries relative to the exact same voiced content without
    # changing the excitation phase: a silent pre-roll advances no cycles.
    # Noise on unvoiced frames is intentionally stochastic, never compared.
    f0 = np.linspace(148, 296, 1350, dtype=np.float32)
    sr = 40000
    a = _render(monkeypatch, _NSFProbe(sr), np.r_[np.zeros(100,np.float32), f0])
    b = _render(monkeypatch, _NSFProbe(sr), np.r_[np.zeros(151,np.float32), f0])
    a, b = a[100*400:], b[151*400:]
    np.testing.assert_allclose(a, b, atol=0.004, rtol=0)
