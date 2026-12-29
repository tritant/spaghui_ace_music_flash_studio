"""Variation mastering EQ. Coefficients from tritant's Stem Mixer (see LICENSE),
nodes/audio_stem_mixer.py (8b77f02a266ebf7031d547d1a4f256a5dd1ad4a2).
The live monitor and offline render now share the same filter equations.
"""
import math

import numpy as np
from scipy.signal import sosfilt


# Biquad filter coefficients (RBJ Audio EQ Cookbook)
# ---------------------------------------------------------------------------
def _biquad_lowshelf(fs: float, f0: float, gain_db: float):
    """Low shelf with the original Stem Mixer bandwidth."""
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * f0 / fs
    sin_w0 = math.sin(w0)
    cos_w0 = math.cos(w0)
    # alpha = sin(w0) * sinh(ln(2)/2 * w0/sin(w0))
    if sin_w0 == 0:
        alpha = 0.0
    else:
        alpha = sin_w0 * math.sinh(math.log(2) / 2.0 * w0 / sin_w0)
    sqrtA_2alpha = 2.0 * math.sqrt(A) * alpha

    b0 =     A * ((A + 1) - (A - 1) * cos_w0 + sqrtA_2alpha)
    b1 = 2 * A * ((A - 1) - (A + 1) * cos_w0)
    b2 =     A * ((A + 1) - (A - 1) * cos_w0 - sqrtA_2alpha)
    a0 =         (A + 1) + (A - 1) * cos_w0 + sqrtA_2alpha
    a1 =    -2 * ((A - 1) + (A + 1) * cos_w0)
    a2 =         (A + 1) + (A - 1) * cos_w0 - sqrtA_2alpha
    return [b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0]

def _biquad_highshelf(fs: float, f0: float, gain_db: float):
    """High shelf with the original Stem Mixer bandwidth."""
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * f0 / fs
    sin_w0 = math.sin(w0)
    cos_w0 = math.cos(w0)
    if sin_w0 == 0:
        alpha = 0.0
    else:
        alpha = sin_w0 * math.sinh(math.log(2) / 2.0 * w0 / sin_w0)
    sqrtA_2alpha = 2.0 * math.sqrt(A) * alpha

    b0 =     A * ((A + 1) + (A - 1) * cos_w0 + sqrtA_2alpha)
    b1 =-2 * A * ((A - 1) + (A + 1) * cos_w0)
    b2 =     A * ((A + 1) + (A - 1) * cos_w0 - sqrtA_2alpha)
    a0 =         (A + 1) - (A - 1) * cos_w0 + sqrtA_2alpha
    a1 =     2 * ((A - 1) - (A + 1) * cos_w0)
    a2 =         (A + 1) - (A - 1) * cos_w0 - sqrtA_2alpha
    return [b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0]


def _biquad_peaking(fs: float, f0: float, gain_db: float, q: float = 0.7):
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * f0 / fs
    cos_w0, sin_w0 = math.cos(w0), math.sin(w0)
    alpha = sin_w0 / (2 * q)

    b0 = 1 + alpha*A
    b1 = -2*cos_w0
    b2 = 1 - alpha*A
    a0 = 1 + alpha/A
    a1 = -2*cos_w0
    a2 = 1 - alpha/A
    return [b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0]


def _value(value, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError('Paramètre d’égaliseur hors limites.')
    return float(value)


def filters(eq, sr):
    """Validate the request and produce immutable, normalized SOS for both channels."""
    if eq is None:
        return ()
    if type(eq) is not dict or type(eq.get('enabled')) is not bool:
        raise ValueError('Réglages d’égaliseur incorrects.')
    sections = []
    for key, func, freq in [('low', _biquad_lowshelf, 100),
                            ('mid', _biquad_peaking, 1000),
                            ('high', _biquad_highshelf, 8000)]:
        band = eq.get(key, {})
        if type(band) is not dict or type(band.get('on', True)) is not bool:
            raise ValueError('Activation de bande incorrecte.')
        f = _value(band.get('freq', freq), 20, 20000)
        gain = _value(band.get('gain', 0), -18, 18)
        args = (_value(band.get('q', .7), .1, 12),) if key == 'mid' else ()
        if eq['enabled'] and band.get('on', True) and abs(gain) > .01:
            # No 0.7 preview calibration: the IIR monitor uses these same coefficients.
            b, a = func(sr, f, gain, *args)
            sections.append(tuple(b + a))
    return tuple(sections)


def equalize(audio, sections, check):
    """Unclamped stereo cascade. Preserve delay state between blocks and round once."""
    if not sections:
        return audio
    sos = np.asarray(sections, dtype=np.float64)
    state = np.zeros((len(sos), 2, 2), dtype=np.float64)
    result = np.empty_like(audio)
    block = 192000
    for start in range(0, audio.shape[1], block):
        check()
        end = start + block
        result[:, start:end], state = sosfilt(sos, audio[:, start:end], axis=1, zi=state)
    return result
