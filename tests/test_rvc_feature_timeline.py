"""The oracle performs seven valid convolutions on the continuous 16 kHz waveform.
No target frame-count formula is used by the model/forward serving the extractor.
The projection repeats one channel to keep resource use independent of real weights.
"""
from types import ModuleType, SimpleNamespace
import sys

import numpy as np
import pytest
import torch
from scipy.signal import resample_poly

from worker.pipelines.rvc_core import features


K = (10, 3, 3, 3, 3, 2, 2)
S = (5, 2, 2, 2, 2, 2, 2)


class SmallEncoder(torch.nn.Module):
    def __init__(self, kernels=K):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        for k, s in zip(kernels, S):
            layer = torch.nn.Conv1d(1, 1, k, stride=s, bias=False)
            with torch.no_grad():
                layer.weight.zero_()
                layer.weight[0, 0, 0] = .5
                layer.weight[0, 0, -1] = .5
            self.layers.append(layer)

    def forward(self, wave):
        x = wave[:, None, :]
        for layer in self.layers:
            x = layer(x)
        return x.transpose(1, 2).expand(-1, -1, 768)


def install_fixture(tmp_path, monkeypatch, kernels=K):
    calls = []
    encoder = SmallEncoder(kernels).eval()

    class HF(torch.nn.Module):
        config = SimpleNamespace(conv_kernel=kernels, conv_stride=S)

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def forward(self, wav_t, **kwargs):
            calls.append(wav_t.shape[-1])
            return SimpleNamespace(last_hidden_state=encoder(wav_t))

    mod = ModuleType("transformers")
    mod.HubertConfig, mod.HubertModel = object, HF
    monkeypatch.setitem(sys.modules, "transformers", mod)
    model_dir = tmp_path / "hubert" / "contentvec"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}")
    (model_dir / "model.safetensors").touch()
    return encoder, calls


def oracle(encoder, audio, sr):
    mono = audio.mean(axis=-1) if audio.ndim == 2 else audio
    g = np.gcd(sr, 16000)
    mono = resample_poly(mono, 16000 // g, sr // g) if sr != 16000 else mono
    with torch.no_grad():
        return encoder(torch.from_numpy(mono)[None])[0, :, 0].clone().numpy()


def test_actual_valid_conv_forward_reproduces_dropped_frames(tmp_path, monkeypatch):
    encoder, _ = install_fixture(tmp_path, monkeypatch)
    wav = np.random.default_rng(3102).standard_normal(3_763_286, dtype=np.float32)
    expected = oracle(encoder, wav, 16000)
    legacy = np.concatenate([oracle(encoder, wav[i:i+480_000], 16000)
                             for i in range(0, len(wav), 480_000)])
    assert (len(expected), len(legacy)) == (11760, 11753)
    arr, backend = features.extract_768_features(wav, 16000, models_cache_dir=str(tmp_path), device="cpu")
    assert backend == "contentvec_cpu"
    np.testing.assert_allclose(arr[:, 0], expected, atol=2e-6, rtol=0)
