# Adapted 2026-12-23 from revision 908b255. GPL-3.0. See LICENSE for source and credits.
"""Spectral decoder for ACE Music Flash, using the release's folded Snake parameters."""

import torch
from torch import nn
from torch.nn import functional as F

from studio_log import log
from .dit import cast_to_input


def _cuda_snake(device):
    # Optional NVRTC kernel through PyTorch. Use explicit FP32 round-to-nearest
    # operations so the multiply and add cannot be contracted into an FMA.
    if device.type != 'cuda' or torch.version.hip:
        return None
    try:
        from torch.cuda.jiterator import _create_jit_fn
        kernel = _create_jit_fn("""
            template <typename T> T ace_snake_f32(T x, T alpha, T inv_beta) {
                float y = sinf(__fmul_rn(x, alpha));
                return __fadd_rn(__fmul_rn(__fmul_rn(y, y), inv_beta), x);
            }
        """)
        # Reject fast-math implementations before applying them to audio.
        x = torch.linspace(-32, 32, 65536, device=device, dtype=torch.float32)
        a, b = x * 0.125, x + 0.7
        if torch.equal(kernel(x, a, b), (x*a).sin_().square_().mul_(b).add_(x)):
            return kernel
        log.info('ACE Music · Snake CUDA · contrôle FP32 différent, activation standard')
    except (ImportError, OSError, AttributeError, RuntimeError, TypeError, AssertionError) as err:
        log.info('ACE Music · Snake CUDA indisponible · %s', str(err)[:160])
    return None


class FoldedSnake(nn.Module):
    def __init__(self, width, channelwise=False):
        super().__init__()
        self.register_buffer("alpha", torch.empty(width))
        self.register_buffer("inverse_beta", torch.empty(width))
        self.shape = (1, -1, 1) if channelwise else (1, 1, 1, -1)

    def forward(self, x, kernel=None):
        alpha = cast_to_input(self.alpha, x, copy=False).view(self.shape)
        beta = cast_to_input(self.inverse_beta, x, copy=False).view(self.shape)
        if kernel is not None:
            return kernel(x, alpha, beta)
        return (x * alpha).sin_().square_().mul_(beta).add_(x)


class Bottleneck(nn.Module):
    def __init__(self, ops):
        super().__init__()
        self.act = FoldedSnake(128, True)
        self.act2 = FoldedSnake(8192, True)
        self.conv1 = ops.Conv1d(128, 8192, 1)
        self.conv2 = ops.Conv1d(8192, 8192, 1)
        self.shortcut = ops.Conv1d(128, 8192, 1)

    def forward(self, x):
        return self.conv2(self.act2(self.conv1(self.act(x)))) + self.shortcut(x)


class SpectralBlock(nn.Module):
    def __init__(self, cin, cout, bins, stride, ops):
        super().__init__()
        kernel = tuple(max(3, 2 * s) for s in stride)
        padding = tuple((k - s) // 2 for k, s in zip(kernel, stride))
        self.stride = stride
        self.act = FoldedSnake(bins)
        self.conv1 = ops.Conv2d(cin, cout, 3, padding=1)
        self.transposed_conv = ops.ConvTranspose2d(cout, cout, kernel, stride=stride, padding=padding)
        self.projection = ops.Conv2d(cin, cout, 1)

    def forward(self, x, compact=False, kernel=None):
        shortcut = self.projection(x)
        y = self.transposed_conv(self.act(self.conv1(self.act(x, kernel)), kernel))
        if self.stride == (1, 1):
            return y + shortcut
        if compact and self.stride[0] == 1:
            # Add the nearest-neighbour residual by broadcasting over the
            # sub-bins. No expanded shortcut or second full-size output.
            y.unflatten(-1, (shortcut.size(-1), self.stride[1])).add_(shortcut.unsqueeze(-1))
            return y
        return y + F.interpolate(shortcut, scale_factor=self.stride, mode="nearest")


class AceMusicFlashDecoder(nn.Module):
    def __init__(self, operations):
        super().__init__()
        self.bottleneck_block = Bottleneck(operations)
        self.pre_split_block = SpectralBlock(1024, 2048, 8, (1, 1), operations)
        self.decoder_stream = nn.Sequential(*[
            SpectralBlock(cin, cout, bins, stride, operations) for cin, cout, bins, stride in (
                (1024, 1024, 8, (2, 2)), (1024, 512, 16, (2, 2)), (512, 512, 32, (1, 2)),
                (512, 512, 64, (1, 2)), (512, 256, 128, (1, 4)), (256, 256, 512, (1, 2)),
                (256, 128, 1024, (1, 2)))])
        self.output_conv = operations.Conv2d(128, 2, 7, padding=3)

    def decode_chunk(self, z, window, compact=False, trim=0, kernel=None):
        b, _, frames = z.shape
        h = self.bottleneck_block(z).reshape(b, 1024, 8, frames).transpose(2, 3)
        audio = []
        for channel in self.pre_split_block(h.contiguous(memory_format=torch.channels_last)).chunk(2, dim=1):
            channel = channel.contiguous(memory_format=torch.channels_last)
            for i, block in enumerate(self.decoder_stream):
                if i == 2 and trim:
                    # Time is now 4x. Later layers only upsample frequency.
                    channel = channel[:, :, trim:-trim, :].contiguous(memory_format=torch.channels_last)
                channel = block(channel, compact, kernel if i >= 2 else None)
            stereo_part = self.output_conv(channel).float()
            del channel
            if trim:
                # Restore the original FFT frame indices and normalization.
                stereo_part = F.pad(stereo_part, (0, 0, trim, trim))
            real, imag = stereo_part.unbind(1)
            spec = F.pad(torch.complex(real, imag).transpose(1, 2), (0, 0, 0, 1))
            audio.append(torch.istft(spec, 4096, 480, window=window, length=frames * 1920 + 240)[:, :frames * 1920])
        return torch.stack(audio, dim=1)

    def _verify(self, z, window, kept, checkpoint):
        # Only regular interior chunks use the reduced path. Their kept span
        # is [64,448) spectral rows. Each of the last five blocks has radius
        # 2 in time, output conv radius 3, ISTFT radius ceil(2048/480) = 5.
        # Keep 24 rows of context on each side (18 needed). No change to
        # chunk starts, FFT sizes, window normalization or stereo order.
        reference = self.decode_chunk(z, window)[:, :, kept]
        kernel = _cuda_snake(z.device)
        candidates = [(40, None), (0, None)]
        if kernel is not None:
            candidates[:0] = [(40, kernel), (0, kernel)]
        for trim, activation in candidates:
            checkpoint()
            try:
                option = dict(compact=True, trim=trim, kernel=activation)
                candidate = self.decode_chunk(z, window, **option)[:, :, kept]
            except (OSError, RuntimeError, TypeError, AssertionError) as err:
                log.info('ACE Music · variante décodeur indisponible · %s', str(err)[:160])
                continue
            if torch.equal(candidate.view(torch.int32), reference.view(torch.int32)):
                log.info('ACE Music · Décodeur FP32 · %d/512 lignes · Snake %s · stéréo vérifiée',
                         512-2*trim, 'fusionné' if activation else 'standard')
                return reference, option
        log.warning('ACE Music · Décodeur FP32 · contrôle différent, décodage standard')
        return reference, {}

    def decode(self, z, checkpoint, on_chunk=None):
        window = torch.hann_window(4096, device=z.device, dtype=torch.float32)
        last = max(0, z.shape[-1] - 128)
        pieces = []
        position = 0
        starts = [*range(0, last, 96), last]
        # Avoid validation overhead for short clips.
        verify = len(starts) >= 10 and z.dtype == torch.float32 and not torch.is_grad_enabled()
        options = {}
        for index, start in enumerate(starts):
            checkpoint()
            end = min(start + 128, z.shape[-1])
            stable = end if start == last else end - 16
            tile = z[:, :, start:end]
            kept = slice((position - start) * 1920, (stable - start) * 1920)
            interior = 0 < index < len(starts)-1
            if verify and index == 1:
                piece, options = self._verify(tile, window, kept, checkpoint)
            else:
                params = options if interior else {}
                piece = self.decode_chunk(tile, window, **params)[:, :, kept]
            pieces.append(piece)
            position = stable
            if on_chunk is not None:
                on_chunk(index + 1, len(starts))
        return torch.cat(pieces, dim=-1)
