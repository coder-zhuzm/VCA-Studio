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


@pytest.mark.parametrize(("seconds", "sr"), [
    (.1, 32_000), (1, 40_000), (12, 44_100), (29.99, 48_000),
    (30, 16_000), (30.01, 44_100), (59.99, 40_000), (60, 48_000),
    (60.01, 32_000), (90, 16_000), (180, 40_000), (235.205375, 44_100),
    (300, 32_000), (600, 16_000),
])
def test_every_retained_index_matches_unbounded_encoder(tmp_path, monkeypatch, seconds, sr):
    encoder, calls = install_fixture(tmp_path, monkeypatch)
    x = np.random.default_rng(2026).standard_normal(round(seconds * sr), dtype=np.float32)
    expected = oracle(encoder, x, sr)
    meta = {}
    out, backend = features.extract_768_features(x, sr, device="cpu", models_cache_dir=str(tmp_path),
                                                  timeline_meta=meta)
    assert out.dtype == np.float32 and out.shape == (len(expected), 768)
    assert backend == meta["backend"] == "contentvec_cpu"
    assert meta["expected_frames"] == meta["actual_frames"] == len(expected)
    assert meta["receptive_field_samples"] == 400 and meta["stride_samples"] == 320
    assert meta["timeline_error_ms"] == 0
    assert max(calls) <= 480000 and len(calls) == len(meta["chunks"])
    ends = [x["frame_stop"] for x in meta["chunks"]]
    assert [x["frame_start"] for x in meta["chunks"]] == [0] + ends[:-1]
    assert ends[-1] == len(expected)
    assert all(x["sample_start"] % 320 == 0 for x in meta["chunks"])
    np.testing.assert_allclose(out[:, 0], expected, atol=2e-6, rtol=0)


def test_batch_same_grid_uses_loaded_model_config(tmp_path, monkeypatch):
    # A different first kernel changes R from 400 to 410 (shape thresholds shift).
    encoder, _ = install_fixture(tmp_path, monkeypatch, kernels=(20,) + K[1:])
    rng = np.random.default_rng(42)
    inputs = [rng.standard_normal((n, 2), dtype=np.float32) for n in (86406, 1056406)]
    events, records = [], []
    arrays, name = features.extract_768_features_batch(
        inputs, 16000, device="cpu", models_cache_dir=str(tmp_path),
        on_item=lambda *args: events.append(args), timeline_meta=records,
    )
    assert events == [(0, 2, name), (1, 2, name)]
    for x, result, record in zip(inputs, arrays, records):
        single, backend = features.extract_768_features(x, 16000, device="cpu", models_cache_dir=str(tmp_path))
        assert backend == name and record["receptive_field_samples"] == 410
        np.testing.assert_array_equal(single, result)
        np.testing.assert_allclose(result[:, 0], oracle(encoder, x, 16000), atol=2e-6, rtol=0)


def test_serialized_torchscript_encoder_single_and_batch(tmp_path, monkeypatch):
    encoder = SmallEncoder().eval()
    traced = torch.jit.trace(encoder, torch.zeros((1, 720)))
    path = tmp_path / "hubert" / "hubert_base.pt"
    path.parent.mkdir()
    traced.save(str(path))
    monkeypatch.delenv("VCA_ALLOW_TEST_FALLBACK", raising=False)
    x = np.random.default_rng(7).standard_normal(970000, dtype=np.float32)
    out, name = features.extract_768_features(x, 16000, device="cpu", models_cache_dir=str(tmp_path))
    batch, name_batch = features.extract_768_features_batch(
        [x], 16000, device="cpu", models_cache_dir=str(tmp_path))
    assert name == name_batch == "contentvec_torchscript"
    np.testing.assert_allclose(out[:, 0], oracle(encoder, x, 16000), atol=2e-6, rtol=0)
    np.testing.assert_array_equal(out, batch[0])


def test_opaque_script_padded_endpoints_keep_existing_grid(tmp_path):
    class CenteredEncoder(torch.nn.Module):
        def forward(self, x):
            # A centered, padded scripted exporter has one more terminal
            # frame than a valid-conv HuBERT on certain source lengths.
            return torch.nn.functional.avg_pool1d(
                torch.nn.functional.pad(x[:, None, :], (160, 160)), 320, 320
            ).transpose(1, 2).expand(-1, -1, 768)

    encoder = CenteredEncoder()
    path = tmp_path / "hubert" / "hubert_base.pt"
    path.parent.mkdir()
    torch.jit.trace(encoder, torch.zeros((1, 720))).save(str(path))
    for n in (23, 3200, 960000, 960075):
        x = np.random.default_rng(5).standard_normal(n, dtype=np.float32)
        meta = {}
        arr, _ = features.extract_768_features(x, 16000, device="cpu", models_cache_dir=str(tmp_path),
                                                timeline_meta=meta)
        expected = encoder(torch.from_numpy(x)[None])[0, :, 0].numpy()
        np.testing.assert_allclose(arr[:, 0], expected, atol=2e-6, rtol=0)
        assert "receptive_field_samples" not in meta
