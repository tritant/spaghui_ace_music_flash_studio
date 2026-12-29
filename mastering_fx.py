"""Optional stereo mastering at 48 kHz. No project, model or GUI dependencies.

Compressor, envelope, waveshaper and M/S adapted from tritant's Stem Mixer (see LICENSE)
nodes/effects.py (1fea323479698a46f627c31cfab5f7a33aece22a).
Use NumPy/SciPy already required by the Studio. Dynamics run on a linked
control envelope with interpolated gains. No clipping of floating point PCM.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import os
import numpy as np
from scipy import fft, ndimage, signal

from .sheet_audio import RATE

# The web panel reads these same defaults, units and bounds from the measure request.
# Each tuple is (label, default, min, max, step, unit).
THRESHOLD = ('Seuil', -20, -60, 0, .5, 'dB')
RATIO = ('Ratio', 2, 1, 20, .1, ':1')
ATTACK = ('Attaque', 12, 1, 100, 1, 'ms')
RELEASE = ('Relâchement', 120, 10, 1000, 5, 'ms')
DEPTH = ('Réduction max.', 3, 0, 12, .5, 'dB')
BANDS = ('low', 'mid', 'high')
BAND_CONTROLS = dict(threshold=THRESHOLD, ratio=RATIO, attack=ATTACK, release=RELEASE,
                     makeup=('Gain', 0, -12, 12, .1, 'dB'))
MODULES = {
    'dynamic': dict(title='EQ dynamique', params=dict(
        freq=('Fréquence', 3200, 40, 18000, 1, 'Hz'), q=('Facteur Q', 1.5, .2, 12, .1, ''),
        threshold=THRESHOLD, depth=DEPTH, ratio=RATIO, attack=ATTACK, release=RELEASE)),
    'resonance': dict(title='Réduction des résonances', params=dict(
        lowHz=('Début', 500, 60, 6000, 10, 'Hz'), highHz=('Fin', 15000, 6100, 20000, 10, 'Hz'),
        contrast=('Émergence', 9, 3, 24, .5, 'dB'), depth=DEPTH)),
    'multiband': dict(title='Compresseur multibande', params=dict(
        cross1=('Graves / médiums', 160, 50, 500, 5, 'Hz'),
        cross2=('Médiums / aigus', 3500, 800, 12000, 50, 'Hz'),
        dryWet=('Mix', 75, 0, 100, 1, '%')),
        bands={k:dict(BAND_CONTROLS, threshold=('Seuil', t, -60, 0, .5, 'dB'))
               for k,t in zip(BANDS, (-16, -20, -24))}),
    'glue': dict(title='Glue Compressor', params=dict(
        threshold=('Seuil', -18, -60, 0, .5, 'dBFS'),
        ratio=('Ratio', 2, 1, 10, .1, '∶1'),
        knee=('Transition (knee)', 6, 0, 18, .5, 'dB'),
        attack=('Attaque', 30, 1, 100, 1, 'ms'),
        release=('Relâchement', 100, 10, 1000, 5, 'ms'),
        autoRelease=('Relâchement auto', 0, 0, 1, 1, ''),
        highpass=('Passe-haut du détecteur', 80, 0, 300, 5, 'Hz'),
        makeup=('Gain de sortie', 0, -12, 12, .1, 'dB'),
        dryWet=('Mix', 100, 0, 100, 1, '%'))),
    'exciter': dict(title='Exciteur harmonique', params=dict(
        freq=('Au-dessus de', 4500, 1000, 14000, 50, 'Hz'),
        drive=('Intensité', 12, 0, 60, 1, ''), mix=('Mix', 10, 0, 100, 1, '%'))),
    'imager': dict(title='Image stéréo', params=dict(
        width=('Largeur', 110, 0, 500, 1, '%'))),
    'limiter': dict(title='Maximiseur True Peak', params=dict(
        ceiling=('Plafond', -1, -6, 0, .1, 'dBTP'), lookahead=('Anticipation', 5, 1, 15, 1, 'ms'),
        release=RELEASE))
}
TARGET = ('Cible intégrée', -16, -24, -8, .5, 'LUFS')


def schema():
    return dict(modules=MODULES, target=TARGET)


def _number(value, spec):
    if type(value) not in (int, float) or not spec[2] <= value <= spec[3]:
        raise ValueError('Réglage hors limites pour « %s ».' % spec[0])
    return float(value)


def _parse(obj, params, extra=()):
    if type(obj) is not dict or set(obj).difference(params, extra):
        raise ValueError('Réglages de mastering incorrects.')
    return {k:_number(obj.get(k, spec[1]), spec) for k,spec in params.items()}


def validate(request):
    """An absent processor is bypassed. Empty parameter maps select module defaults."""
    if request is None:
        request = {}
    if type(request) is not dict or set(request).difference(MODULES, {'target'}):
        raise ValueError('Chaîne de mastering incorrecte.')
    active = {}
    for key, spec in MODULES.items():
        if key not in request:
            continue
        obj = request[key]
        active[key] = _parse(obj, spec['params'], spec.get('bands', {}))
        if key == 'glue' and active[key]['autoRelease'] not in (0, 1):
            raise ValueError('Relâchement automatique incorrect.')
        for band, params in spec.get('bands', {}).items():
            band_data = obj.get(band, {})
            if band_data is not None:
                active[key][band] = _parse(band_data, params)
    return active, _number(request.get('target', TARGET[1]), TARGET)


# Control rate 1 kHz. The same envelope is applied to L and R.
HOP = RATE // 1000
BLOCK = RATE * 6
MARGIN = RATE


def _peaks(audio):
    values = np.maximum(np.abs(audio[0]), np.abs(audio[1]))
    return np.maximum.reduceat(values, np.arange(0, len(values), HOP))


def _envelope_follower(sidechain, attack_coef, release_coef):
    env = np.empty(len(sidechain), dtype=np.float64)
    envelope = 0.0
    for i, sample in enumerate(sidechain):
        x = float(sample)
        if x > envelope:
            envelope = attack_coef * envelope + (1.0 - attack_coef) * x
        else:
            envelope = release_coef * envelope + (1.0 - release_coef) * x
        env[i] = envelope
    return env


def _compressor(peaks, p, traces=None, name=None):
    env = _envelope_follower(peaks, math.exp(-1 / p['attack']), math.exp(-1 / p['release']))
    env_db = 20 * np.log10(np.maximum(env, 1e-10))
    over = env_db - p['threshold']
    knee_db = 2.5
    half_knee = knee_db / 2
    slope = 1 - 1 / p['ratio']
    knee_factor = ((over + half_knee) ** 2) / (2 * knee_db) * slope
    reduction = np.where(over >= half_knee, over * slope, np.where(over > -half_knee, knee_factor, 0))
    if 'depth' in p:
        reduction = np.minimum(reduction, p['depth'])
    if traces is not None:
        traces.gain(name, reduction)
    # Manual band makeup. Overall loudness is set once at the output.
    return 10 ** ((p.get('makeup', 0) - reduction) / 20)


def _interpolate(gains, start, end):
    lo = max(0, start // HOP - 1)
    hi = min(len(gains), (end + HOP - 1) // HOP + 1)
    return np.interp(np.arange(start, end), np.arange(lo, hi)*HOP + (HOP-1)*.5,
                     gains[lo:hi]).astype('f')


def _blocks(n, check):
    for start in range(0, n, BLOCK):
        check()
        end = min(n, start + BLOCK)
        left = max(0, start - MARGIN)
        yield slice(left, min(n, end + MARGIN)), slice(start-left, end-left), slice(start, end)


def _zero_phase(sos, data):
    return signal.sosfiltfilt(sos, data, axis=1, padlen=min(1024, data.shape[1]-1)).astype('f')


def _band_gain(band, p, mix, check, traces=None, name=None):
    # Return only the correction: unchanged bands sum to the original sample for sample.
    gains = (_compressor(_peaks(band), p, traces, name) - 1) * mix
    for _, _, out in _blocks(band.shape[1], check):
        band[:, out] *= _interpolate(gains, out.start, out.stop)
    return band


def _dynamic(audio, p, check, traces=None):
    if not p['depth'] or p['ratio'] == 1:
        return audio
    w = 2 * math.pi * p['freq'] / RATE
    alpha = math.sin(w) / (2 * p['q'])
    sos = np.array([[alpha/(1+alpha), 0., -alpha/(1+alpha), 1.,
                     -2*math.cos(w)/(1+alpha), (1-alpha)/(1+alpha)]])
    band = np.empty_like(audio)
    for src, crop, out in _blocks(audio.shape[1], check):
        band[:, out] = _zero_phase(sos, audio[:, src])[:, crop]
    return audio + _band_gain(band, p, 1, check, traces, 'dynamic')


def _multiband(audio, p, check, traces=None):
    mix = p['dryWet'] / 100
    bands = [k for k in BANDS if k in p and (p[k]['ratio'] != 1 or p[k]['makeup'])]
    if not bands or not mix:
        return audio
    low = signal.butter(2, p['cross1'], fs=RATE, output='sos')
    upper = signal.butter(2, p['cross2'], fs=RATE, output='sos')
    # Complementary bands with zero relative delay. Store low and high, derive the mid residual.
    lo = np.empty_like(audio)
    hi = np.empty_like(audio)
    for src, crop, out in _blocks(audio.shape[1], check):
        lo[:, out] = _zero_phase(low, audio[:, src])[:, crop]
        hi[:, out] = audio[:, out] - _zero_phase(upper, audio[:, src])[:, crop]
    result = audio.copy()
    if 'mid' in bands:
        mid = audio - lo
        mid -= hi
        result += _band_gain(mid, p['mid'], mix, check, traces, 'mid')
        del mid
    if 'low' in bands:
        result += _band_gain(lo, p['low'], mix, check, traces, 'low')
    if 'high' in bands:
        result += _band_gain(hi, p['high'], mix, check, traces, 'high')
    return result


def _glue(audio, p, check, traces=None):
    """Full-band bus compressor. One gain curve for both channels at 1 kHz."""
    mix = p['dryWet'] / 100
    if not mix or (p['ratio'] == 1 and not p['makeup']):
        return audio
    check()
    # Filter only the detector. Max over channels avoids phase cancellation.
    detector = audio
    if p['highpass']:
        sos = signal.butter(2, p['highpass'], btype='highpass', fs=RATE, output='sos')
        detector = signal.sosfilt(sos, audio, axis=1)
    # A short causal peak hold prevents cycle-by-cycle gain modulation.
    peaks = ndimage.maximum_filter1d(_peaks(detector), 5, origin=2, mode='nearest')
    db = 20 * np.log10(np.maximum(peaks, 1e-10))
    over = db - p['threshold']
    knee = p['knee']
    demand = np.maximum(over, 0.)
    if knee:
        middle = np.abs(over) < knee/2
        demand[middle] = (over[middle] + knee/2)**2 / (2*knee)
    demand *= 1 - 1/p['ratio']

    attack = math.exp(-1/p['attack'])
    if p['autoRelease']:
        # A brief transient recovers quickly. A sustained passage charges
        # the slower envelope, which holds the gain back during its decay.
        fast = _envelope_follower(demand, attack, math.exp(-1/65))
        slow = _envelope_follower(fast, math.exp(-1/180), math.exp(-1/350))
        reduction = np.maximum(fast, slow)
    else:
        reduction = _envelope_follower(demand, attack, math.exp(-1/p['release']))
    if traces is not None:
        traces.gain('glue', reduction)
        traces.gain('glueLevel', np.clip(db + 60, 0, 60))

    # Parallel blend in linear amplitude. Makeup acts on the wet path only.
    gains = 1 + mix * (10**((p['makeup'] - reduction)/20) - 1)
    result = np.empty_like(audio)
    for _, _, out in _blocks(audio.shape[1], check):
        result[:, out] = audio[:, out] * _interpolate(gains, out.start, out.stop)
    return result


def _resonance(audio, p, check, traces=None):
    """Attenuate persistent narrow peaks relative to the local spectral floor.
    A shared real-valued mask preserves stereo phase. Add only the correction.
    """
    if not p['depth']:
        return audio
    size, hop, batch = 4096, 1024, 96
    win = signal.windows.hann(size, sym=False).astype('f')
    count = audio.shape[1]
    result = audio.copy()
    freq = fft.rfftfreq(size, 1/RATE)
    zone = (freq >= p['lowHz']) & (freq <= p['highHz'])
    # 75% overlap. Sum of squared periodic Hann windows is 1.5.
    frame_count = (count + size - 1) // hop
    for first in range(0, frame_count, batch):
        check()
        last = min(first + batch, frame_count)
        # Halo frames keep temporal smoothing continuous across batches.
        left = (first-2)*hop - (size-hop)
        right = (last+1)*hop + hop
        region = audio[:, max(0,left):min(count,right)]
        chunk = np.pad(region, ((0,0),(max(0,-left),max(0,right-count))))
        frames = np.lib.stride_tricks.sliding_window_view(chunk, size, axis=1)[:, ::hop]
        spec = fft.rfft(frames * win, axis=-1)
        power = np.abs(spec[0])**2 + np.abs(spec[1])**2
        db = 10*np.log10(np.maximum(power, 1e-16))
        floor = ndimage.uniform_filter1d(db, 23, axis=1, mode='reflect')
        excess = np.maximum(0, db - floor - p['contrast'])
        # Require a feature to outlast a single transient. Avoid amplifying gaps.
        excess = ndimage.minimum_filter1d(excess, 3, axis=0)
        reduction = ndimage.uniform_filter1d(np.minimum(excess, p['depth']), 3, axis=0)
        reduction = ndimage.gaussian_filter1d(reduction, .8, axis=1)
        reduction[:, ~zone] = 0
        if traces is not None:
            traces.resonance(reduction[2:-2])
        mask = 10 ** (-reduction[2:-2]/20) - 1
        correction = fft.irfft(spec[:, 2:-2]*mask, n=size, axis=-1)
        correction *= win/1.5
        for i in range(last-first):
            pos = (first+i)*hop - (size-hop)
            a, b = max(0,pos), min(count,pos+size)
            result[:, a:b] += correction[:, i, a-pos:b-pos]
    return result


def _distortion_curve(x, drive):
    deg = math.pi / 180.0
    return (3 + drive) * x * 20 * deg / (math.pi + drive * np.abs(x))


def _exciter(audio, p, check):
    if not p['drive'] or not p['mix']:
        return audio
    hp = signal.butter(2, p['freq'], btype='highpass', fs=RATE, output='sos')
    result = audio.copy()
    for src, crop, out in _blocks(audio.shape[1], check):
        # Oversample only the nonlinear high-band path. Keep the dry signal intact.
        high = _zero_phase(hp, audio[:, src])
        up = signal.resample_poly(high, 4, 1, axis=1)
        added = _distortion_curve(up, p['drive']) - _distortion_curve(up, 0)
        wet = signal.resample_poly(added, 1, 4, axis=1)
        result[:, out] += _zero_phase(hp, wet)[:, crop] * np.float32(p['mix']/100)
    return result


def _imager(audio, p, check):
    width = np.float32(p['width']/100)
    if width == 1:
        return audio
    result = np.empty_like(audio)
    for _, _, out in _blocks(audio.shape[1], check):
        wf = audio[:, out]
        mid = (wf[0] + wf[1]) * .5
        side = (wf[0] - wf[1]) * .5
        side = side * width
        result[0, out] = mid + side
        result[1, out] = mid - side
    return result


PROCESSORS = dict(dynamic=_dynamic, resonance=_resonance, multiband=_multiband,
                  glue=_glue, exciter=_exciter, imager=_imager)


def process(audio, active, check, progress, traces=None):
    for key, fn in PROCESSORS.items():
        if key in active:
            check()
            progress(MODULES[key]['title'])
            if key in ('dynamic','resonance','multiband','glue'):
                audio = fn(audio, active[key], check, traces)
            else:
                before = audio
                audio = fn(audio, active[key], check)
                if key == 'exciter' and traces is not None:
                    traces.difference(key, before, audio)
                del before
    return audio


# 8x windowed-sinc intersample peak estimate. Extra samples on each side cover
# the whole interpolation kernel, including at the internal chunk boundaries.
_TP = 8
_TP_FIR = signal.firwin(48*_TP+1, 1/_TP, window=('kaiser', 9.)).astype('f')


def peak_envelope(audio, check):
    n = audio.shape[1]
    peaks = np.empty((n + HOP-1)//HOP, dtype='f')
    def scan(start):
        check()
        stop = min(n, start+BLOCK)
        left = max(0, start-32)
        section = audio[:, left:min(n, stop+32)]
        up = signal.resample_poly(section, _TP, 1, axis=1, window=_TP_FIR)
        up = up[:, (start-left)*_TP:(stop-left)*_TP]
        values = np.abs(up).max(axis=0)
        block = np.maximum.reduceat(values, np.arange(0, len(values), _TP*HOP))
        peaks[start//HOP:(stop+HOP-1)//HOP] = np.maximum(block, _peaks(audio[:, start:stop]))

    # Independent FIR windows with the original 32-sample halo. Workers write
    # disjoint 1 ms bins. Keep short takes serial and bound temporary storage.
    starts = range(0, n, BLOCK)
    workers = min(4, os.cpu_count() or 1, len(starts))
    if workers < 2:
        for start in starts:
            scan(start)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(scan, starts):
                check()
    return peaks


def maximize(audio, p, check, traces=None):
    """Stereo linked look-ahead attenuation, then check the actual emitted PCM."""
    limit = 10**(p['ceiling']/20)
    peaks = peak_envelope(audio, check)
    reduction = None
    if peaks.max() > limit:
        ahead = int(p['lookahead'])
        held = ndimage.maximum_filter1d(peaks, 2*ahead+3, mode='nearest')
        need = np.maximum(0, 20*np.log10(np.maximum(held, 1e-12)/limit))
        # Instant attack on the look-ahead envelope, smooth return to unity.
        reduction = _envelope_follower(need, 0., math.exp(-1 / p['release']))
        reduction = ndimage.uniform_filter1d(reduction, 2*ahead+1, mode='nearest')
        gains = 10**(-reduction/20)
        for _, _, out in _blocks(audio.shape[1], check):
            audio[:, out] *= _interpolate(gains, out.start, out.stop)
        peaks = peak_envelope(audio, check)
        peak = float(peaks.max())
        if peak > limit:
            audio *= np.float32(limit/peak * .999999)
            if traces is not None:
                reduction -= 20*math.log10(limit/peak * .999999)
            peak = float(peak_envelope(audio, check).max())
    else:
        peak = float(peaks.max())
    if traces is not None:
        traces.gain('limiter', reduction if reduction is not None else np.zeros_like(peaks))
        traces.gain('tp', -20*np.log10(np.maximum(peaks, 1e-12)))
    return 20*math.log10(peak) if peak else None
