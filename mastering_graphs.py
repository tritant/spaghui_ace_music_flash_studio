"""Read-only display traces for the Variation mastering panel.

Keep bounded summaries in the monitor response, separate from the exported WAV.
"""
from base64 import b64encode

import numpy as np
from scipy import fft, signal


def _pack(values, rate, scale):
    data = np.clip(np.rint(values * scale), 0, 255).astype('u1')
    return dict(rate=rate, scale=scale, width=data.shape[-1] if data.ndim > 1 else 1,
                bytes=b64encode(data.tobytes()).decode('ascii'))


def _bands(values):
    # 96 logarithmic cells. Group detected peaks without averaging away narrow notches.
    edges = np.geomspace(20, 20000, 97)
    bins = np.searchsorted(fft.rfftfreq(4096, 1/48000), edges)
    return np.maximum.reduceat(values[:, :bins[-1]], bins[:-1], axis=1)


class Traces:
    def __init__(self):
        self.data = {}
        self.notches = []

    def gain(self, name, reduction):
        # The detector runs at 1 kHz. Keep peak reduction in 50 ms windows.
        reducer = np.minimum if name == 'tp' else np.maximum
        values = reducer.reduceat(reduction, np.arange(0, len(reduction), 50))
        self.data[name] = _pack(values, 20, 4)

    def resonance(self, reduction):
        self.notches.append(_bands(reduction))

    def difference(self, name, before, after):
        # A Hann-windowed spectrum of the actual removed/added signal every 100 ms.
        win = signal.windows.hann(4096, sym=False).astype('f')
        n = before.shape[1]
        bins = []
        for pos in range(0, n, 4800*96):
            end = min(n, pos + 4800*96)
            piece = before[:, pos:end] - after[:, pos:end]
            missing = (end-pos-1)//4800*4800 + 4096 - piece.shape[1]
            if missing > 0:
                piece = np.pad(piece, ((0,0), (0,missing)))
            frames = np.lib.stride_tricks.sliding_window_view(piece, 4096, axis=1)[:,::4800]
            magnitudes = np.abs(fft.rfft(frames * win, axis=-1)).max(axis=0) / 1024
            bins.append(_bands(magnitudes))
        self.data[name] = _pack(-20*np.log10(np.maximum(np.concatenate(bins), 1e-12)), 10, 2)

    def payload(self):
        if self.notches:
            values = np.concatenate(self.notches)
            self.data['resonance'] = _pack(values[1:], 48000/1024, 16)
        return self.data
