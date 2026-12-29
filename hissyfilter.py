"""Optional post-decoder filter for Cover and Composer, applied to stereo 48 kHz PCM.

Adapted from acemusic/backend/pytorch/hissyfilter.py and backend/post_filter.py
(ACE-Music/ACE-Music-V1-Flash d1842dcfa8fc9a6fecbd65273777b2a19b66ee34).
Copyright ACE Music contributors. Apache-2.0. See LICENSE_ACE.txt.
Modified 2026-12-26 for Studio channel layout, cancellation and local model reuse.
The optional weights are subject to the ACE Music v1 Flash Community License.
"""
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from . import provision

# Pinned from acemusic/data/addons.json, same revision as the filter.
NAME = "hissyfilter.safetensors"
SPEC = {
    "url": "https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter/resolve/"
           "514702c059ac71b1518a768dda3e0cf0bf7fe771/hissyfilter.safetensors",
    "size": 952200,
    "sha256": "74f58da31229bf72b22a19006f5ce66076ae7c3e74aabccc6726f52b1a1ec1ee",
}

RATE = 48_000
# The network sees 0.68 s to each side: 64 STFT hops and half a window. Audio closer than MARGIN
# to a cut was computed from missing context, so it is computed again or thrown away.
MARGIN = RATE * 3 // 4
FADE = RATE // 2
# 10 s at a time: memory grows with this length, not with the song.
CHUNK = RATE * 10


def spans(total):
    """``(start, end)`` of each pass over a long recording; neighbours share two margins and a fade."""
    result, start = [], 0
    while True:
        end = min(total, start + CHUNK)
        start = max(0, end - CHUNK)  # a short tail reaches back instead
        result.append((start, end))
        if end == total:
            return result
        start += CHUNK - 2 * MARGIN - FADE


class ChannelNorm(nn.Module):
    """Layer norm over the channels of each cell, so the output is independent of the length."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, h):
        return self.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, channels, time, frequency):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=(frequency, time), dilation=(frequency, time))
        self.mix = nn.Conv2d(channels, channels, 1)
        self.norm = ChannelNorm(channels)

    def forward(self, h):
        return h + self.mix(F.gelu(self.conv(self.norm(h))))


class Hissyfilter(nn.Module):
    def __init__(self, channels=48):
        super().__init__()
        self.inp = nn.Conv2d(6, channels, 3, padding=1)
        dilations = ((1, 1), (2, 1), (4, 2), (8, 1), (16, 4), (1, 2), (2, 1), (4, 1), (8, 2), (16, 1))
        self.blocks = nn.Sequential(*(Block(channels, time, frequency) for time, frequency in dilations))
        self.out = nn.Conv2d(channels, 4, 3, padding=1)
        self.register_buffer("window", torch.hann_window(4096), persistent=False)

    def gain(self, spectrum, strength):
        magnitude = spectrum.abs()
        compressed = spectrum / (magnitude + 1e-5).pow(0.7)
        x = torch.cat((compressed.real, compressed.imag, (magnitude + 1e-5).log() * 0.2), 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            out = self.out(self.blocks(self.inp(x))).float()
        gain = 1 + torch.complex(out[:, 0:2], out[:, 2:4])
        if strength != 1:
            gain = torch.polar((gain.abs() + 1e-8).pow(strength), gain.angle() * strength)
        return gain

    def once(self, audio, strength):
        """[2, samples] in one pass."""
        mid_side = torch.stack((audio.mean(0), (audio[0] - audio[1]) * 0.5))
        spectrum = torch.stft(mid_side, 4096, 480, window=self.window, return_complex=True)
        spectrum = spectrum * self.gain(spectrum[None], strength)[0]
        mid, side = torch.istft(spectrum, 4096, 480, window=self.window, length=audio.shape[-1])
        return torch.stack((mid + side, mid - side))

    def forward(self, audio, strength, progress):
        """Studio PCM stays in [channel, sample] order throughout the filter."""
        total = audio.shape[-1]
        if total <= CHUNK:
            progress("Hissyfilter")
            return self.once(audio, strength)
        windows = spans(total)
        ramp = torch.linspace(0, 1, FADE, device=audio.device)
        out, weights = torch.zeros_like(audio), audio.new_zeros(total)
        for index, (start, end) in enumerate(windows):
            progress("Hissyfilter", index, len(windows))
            weight = audio.new_ones(end - start)
            if start > 0:
                weight[:MARGIN] = 0
                weight[MARGIN : MARGIN + FADE] = ramp
            if end < total:
                weight[-MARGIN:] = 0
                weight[-MARGIN - FADE : -MARGIN] = ramp.flip(0)
            out[:, start:end] += self.once(audio[:, start:end], strength) * weight
            weights[start:end] += weight
        progress("Hissyfilter", len(windows), len(windows))
        return out / weights.clamp_min(1e-6)


def ensure_weights(root, progress):
    with provision.locked(root, progress):
        return provision.weights(root / "hissyfilter", {NAME: SPEC}, progress)[NAME]


@torch.inference_mode()
def apply(audio, strength, root, device, progress):
    """Run only for an explicitly requested filter. Return stereo float32 NumPy."""
    strength = float(strength)
    if not 0 <= strength <= 1:
        raise ValueError("Intensité Hissyfilter attendue entre 0 et 1.")
    if not strength or audio.shape[-1] <= 2048:  # STFT uses 2048 samples of reflect padding.
        return audio
    path = ensure_weights(root, progress)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = Hissyfilter()
    model.load_state_dict(load_file(str(path)))
    model.to(device).eval().requires_grad_(False)
    data = torch.as_tensor(audio, device=device, dtype=torch.float32)
    result = model(data, strength, progress)
    if not torch.isfinite(result).all():
        raise ValueError("Sortie Hissyfilter non finie.")
    return result.cpu().numpy()
