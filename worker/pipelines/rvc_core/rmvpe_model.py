"""MIT-licensed RMVPE (Robust Model for Voice Pitch Estimation) PyTorch architecture.

Matches the official `rmvpe.pt` state_dict keys used by RVC v2 so standard
pretrained weights load directly with `strict=True` (no fairseq or external repo needed).
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_MELS = 128
N_CLASS = 360
SAMPLE_RATE = 16000
HOP_LENGTH = 160  # 10ms @ 16kHz
WIN_LENGTH = 1024
MEL_FMIN = 30.0
MEL_FMAX = 8000.0


def _hz_to_mel_htk(freqs: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + freqs / 700.0)


def _mel_to_hz_htk(mels: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)


def _create_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = WIN_LENGTH,
    n_mels: int = N_MELS,
    fmin: float = MEL_FMIN,
    fmax: float = MEL_FMAX,
) -> np.ndarray:
    """Slaney-normalized HTK mel filterbank matching librosa.filters.mel(..., htk=True)."""
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    min_mel = _hz_to_mel_htk(np.array([fmin]))[0]
    max_mel = _hz_to_mel_htk(np.array([fmax]))[0]
    mels = np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64)
    mel_f = _mel_to_hz_htk(mels)

    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


class MelSpectrogram(nn.Module):
    def __init__(
        self,
        n_mel_channels: int = N_MELS,
        sampling_rate: int = SAMPLE_RATE,
        win_length: int = WIN_LENGTH,
        hop_length: int = HOP_LENGTH,
        mel_fmin: float = MEL_FMIN,
        mel_fmax: float = MEL_FMAX,
        clamp: float = 1e-5,
    ) -> None:
        super().__init__()
        self.n_fft = win_length
        self.win_length = win_length
        self.hop_length = hop_length
        self.clamp = clamp
        mel_basis = _create_mel_filterbank(
            sr=sampling_rate,
            n_fft=win_length,
            n_mels=n_mel_channels,
            fmin=mel_fmin,
            fmax=mel_fmax,
        )
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis), persistent=False)
        self.register_buffer("hann_window", torch.hann_window(win_length), persistent=False)

    def forward(self, audio: torch.Tensor, center: bool = True) -> torch.Tensor:
        fft = torch.stft(
            audio.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.hann_window.to(audio.device),
            center=center,
            pad_mode="reflect",
            return_complex=True,
        )
        magnitude = torch.abs(fft)
        mel = torch.matmul(self.mel_basis.to(audio.device), magnitude)
        return torch.log(torch.clamp(mel, min=self.clamp))


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, (1, 1))
            self.is_shortcut = True
        else:
            self.is_shortcut = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_shortcut:
            return self.conv(x) + self.shortcut(x)
        return self.conv(x) + x


class ResEncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int] | None,
        n_blocks: int = 1,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_blocks = n_blocks
        self.kernel_size = kernel_size
        self.conv = nn.ModuleList()
        self.conv.append(ConvBlockRes(in_channels, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv.append(ConvBlockRes(out_channels, out_channels, momentum))
        if kernel_size is not None:
            self.pool = nn.AvgPool2d(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        for block in self.conv:
            x = block(x)
        if self.kernel_size is not None:
            return x, self.pool(x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        in_size: int,
        n_encoders: int,
        kernel_size: tuple[int, int],
        n_blocks: int,
        out_channels: int = 16,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_encoders = n_encoders
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        self.latent_channels = []
        for _ in range(self.n_encoders):
            self.layers.append(ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum=momentum))
            self.latent_channels.append([out_channels, in_size])
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_size = in_size
        self.out_channel = out_channels

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, List[torch.Tensor]]:
        concat_tensors: List[torch.Tensor] = []
        x = self.bn(x)
        for layer in self.layers:
            t, x = layer(x)
            concat_tensors.append(t)
        return x, concat_tensors


class Intermediate(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_inters: int, n_blocks: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.n_inters = n_inters
        self.layers = nn.ModuleList()
        self.layers.append(ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum))
        for _ in range(self.n_inters - 1):
            self.layers.append(ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ResDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
        n_blocks: int = 1,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.n_blocks = n_blocks
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(3, 3),
                stride=stride,
                padding=(1, 1),
                output_padding=out_padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList()
        self.conv2.append(ConvBlockRes(out_channels * 2, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv2.append(ConvBlockRes(out_channels, out_channels, momentum))

    def forward(self, x: torch.Tensor, concat_tensor: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat((x, concat_tensor), dim=1)
        for block in self.conv2:
            x = block(x)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_decoders: int,
        stride: tuple[int, int],
        n_blocks: int,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.n_decoders = n_decoders
        for _ in range(self.n_decoders):
            out_channels = in_channels // 2
            self.layers.append(ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum))
            in_channels = out_channels

    def forward(self, x: torch.Tensor, concat_tensors: List[torch.Tensor]) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, concat_tensors[-1 - i])
        return x


class DeepUnet(nn.Module):
    def __init__(
        self,
        kernel_size: tuple[int, int],
        n_blocks: int,
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(in_channels, N_MELS, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = Intermediate(
            self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks
        )
        self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, concat_tensors = self.encoder(x)
        x = self.intermediate(x)
        x = self.decoder(x, concat_tensors)
        return x


class BiGRU(nn.Module):
    def __init__(self, input_features: int, hidden_features: int, num_layers: int) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_features,
            hidden_features,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[0]


class E2E(nn.Module):
    """Official RMVPE E2E architecture matching `rmvpe.pt` state_dict."""

    def __init__(
        self,
        n_blocks: int = 4,
        n_gru: int = 1,
        kernel_size: tuple[int, int] = (2, 2),
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.unet = DeepUnet(kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels)
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        if n_gru:
            self.fc = nn.Sequential(
                BiGRU(3 * N_MELS, 256, n_gru),
                nn.Linear(512, N_CLASS),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(3 * N_MELS, N_CLASS),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        mel = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2)
        x = self.fc(x)
        return x


class RMVPEInference:
    """High-level wrapper for running `rmvpe.pt` on 16kHz audio with 32-frame padding & chunking."""

    def __init__(self, weight_path: str, device: str = "cpu", is_half: bool = False) -> None:
        self.device = device
        self.is_half = bool(is_half and str(device).startswith("cuda"))
        self.mel_extractor = MelSpectrogram().to(device)
        model = E2E(n_blocks=4, n_gru=1, kernel_size=(2, 2), en_de_layers=5, inter_layers=4, in_channels=1, en_out_channels=16)
        ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
            ckpt = ckpt["model"]
        model.load_state_dict(ckpt, strict=True)
        model.eval()
        if self.is_half:
            model = model.half()
        self.model = model.to(device)
        cents = 20.0 * np.arange(N_CLASS, dtype=np.float32) + 1997.3794084376191
        self.cents_mapping = np.pad(cents, (4, 4))

    @torch.no_grad()
    def _mel2hidden(self, mel: torch.Tensor) -> np.ndarray:
        n_frames = mel.shape[-1]
        n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
        if n_pad > 0:
            mel = F.pad(mel, (0, n_pad), mode="constant")
        mel = mel.half() if self.is_half else mel.float()
        hidden = self.model(mel)
        return hidden[:, :n_frames].float().cpu().numpy()

    def _decode(self, hidden: np.ndarray, thred: float = 0.03) -> np.ndarray:
        center = np.argmax(hidden, axis=1)
        salience = np.pad(hidden, ((0, 0), (4, 4)))
        starts = center
        ends = center + 9
        product_sum = np.zeros(len(center), dtype=np.float32)
        weight_sum = np.zeros(len(center), dtype=np.float32)
        for i in range(len(center)):
            s, e = int(starts[i]), int(ends[i])
            w = salience[i, s:e]
            c = self.cents_mapping[s:e]
            product_sum[i] = float(np.sum(w * c))
            weight_sum[i] = float(np.sum(w))
        cents = product_sum / np.maximum(weight_sum, 1e-8)
        f0 = 10.0 * (2.0 ** (cents / 1200.0))
        max_sal = np.max(hidden, axis=1)
        f0[max_sal <= thred] = 0.0
        return f0.astype(np.float32)

    @torch.no_grad()
    def infer_from_audio(self, audio_16k: np.ndarray, thred: float = 0.03) -> np.ndarray:
        wav = torch.from_numpy(audio_16k.astype(np.float32)).unsqueeze(0).to(self.device)
        mel = self.mel_extractor(wav, center=True)
        # Chunk long sequences (max 3000 frames = 30s per pass) to keep 2060S VRAM low
        n_frames = mel.shape[-1]
        max_chunk = 3000
        if n_frames <= max_chunk:
            hidden = self._mel2hidden(mel)[0]
        else:
            chunks = []
            for start in range(0, n_frames, max_chunk):
                sub = mel[:, :, start : start + max_chunk]
                chunks.append(self._mel2hidden(sub)[0])
            hidden = np.concatenate(chunks, axis=0)
        return self._decode(hidden, thred=thred)
