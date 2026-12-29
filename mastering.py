"""Stereo 48 kHz mastering. No graph, generation model or project state."""
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from scipy.io import wavfile

from .sheet_audio import RATE, integrated_lufs, track_gain
from .variation_denoise import denoise
from .mastering_eq import equalize, filters
from . import mastering_fx as fx


@dataclass(frozen=True)
class Chain:
    hissy: bool = False
    denoising: bool = True
    db: float = 3.
    eq: dict | None = None
    rack: dict | None = None

    def __post_init__(self):
        if type(self.hissy) is not bool or type(self.denoising) is not bool:
            raise ValueError('Activation des filtres incorrecte.')
        if type(self.db) not in (int, float) or not 0 <= self.db <= 12:
            raise ValueError('Débruitage attendu entre 0 et 12 dB.')
        object.__setattr__(self, '_sections', filters(self.eq, RATE))
        active, target = fx.validate(self.rack)
        object.__setattr__(self, '_active', active)
        object.__setattr__(self, '_target', target)

    def render(self, raw, *, check, progress, hissy_filter, meters=None, traces=None, monitor_gain=None):
        """Process [2, samples] once, retaining float headroom. Never apply monitor gains."""
        check()
        audio = raw
        if self.hissy:
            audio = hissy_filter(audio, progress)
            if traces is not None:
                traces.difference('hissy', raw, audio)
            check()
        if monitor_gain is None and self.denoising and self.db:
            progress('Débruitage · %g dB' % self.db)
            before = audio
            audio = denoise(audio, self.db, check)
            if traces is not None:
                traces.difference('denoise', before, audio)
            del before
        if self._sections:
            progress('Égaliseur paramétrique')
            audio = equalize(audio, self._sections, check)
        audio = fx.process(audio, self._active, check, progress, traces)
        # Live blocks and their export share the gain measured on the source.
        gain = track_gain(audio.T, check, target=self._target) if monitor_gain is None else monitor_gain
        output = audio * np.float32(gain)
        if 'limiter' in self._active:
            progress('Maximiseur True Peak · ×8')
            tp = fx.maximize(output, self._active['limiter'], check, traces)
            if meters is not None:
                meters['truePeak'] = tp
        if output.shape != raw.shape or not np.isfinite(output).all():
            raise ValueError('Sortie du mastering invalide.')
        check()
        return output, gain


def measure(audio):
    """Measure each actual file independently, including older normalized masters."""
    peak = float(np.max(np.abs(audio)))
    lufs = integrated_lufs(audio.T, lambda: None)
    return dict(peak=peak, lufs=lufs, frames=audio.shape[1])


def wav_bytes(audio):
    stream = BytesIO()
    wavfile.write(stream, RATE, audio.T)
    return stream.getvalue()
