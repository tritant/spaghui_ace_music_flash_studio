"""Short overlapping monitor blocks. Only the Export action renders an entire take."""
from functools import lru_cache
import json
import math

import numpy as np
from scipy import signal

from . import audio, mastering, variation_denoise as noise
from .mastering_graphs import Traces
from .sheet_audio import K_WEIGHT

RATE = audio.RATE
# 4096 samples align the denoiser percentile anchors, 3072 align dynamics and STFT.
GRID = 12288
TILE = 16 * GRID
HALO = 13 * GRID


def source(path):
    # The selector identifies the exact WAV for both comparison and export.
    stat = path.stat()
    if stat.st_size > audio.LIMIT * 8 + 4096:
        raise ValueError('WAV trop long.')
    return (path, stat.st_mtime_ns, stat.st_size)


def read(key, start=0, stop=None):
    path = key[0]
    # Covers and compositions use packed PCM24. Only unpack the requested
    # interval during playback, even for long songs. Never cache a file handle.
    if start or stop is not None:
        count = audio._pcm24_frames(path)
        if count:
            frames = audio._mapped24(path, count)[start:stop]
            return audio.stereo(audio._unpack24(frames).T, RATE), count
    raw = audio.read(path)
    if raw.shape[1] > audio.LIMIT:
        raise ValueError('WAV trop long.')
    pcm = raw[:, start:stop].copy()
    return audio.stereo(pcm, RATE), raw.shape[1]


def noop(*args):
    pass


@lru_cache(maxsize=6)
def masks(key, tile):
    # No WAV handles in the cache. Use the same frequency bins, neighbourhoods
    # and frame grid as the full render, independent of slider changes.
    left = max(0, tile-HALO)
    pcm, _ = read(key, left, tile+TILE+HALO)
    window = signal.windows.hann(noise.N, sym=False).astype('f')
    frames = noise.frames_for(pcm.T)
    levels = noise.analyse(frames, window, noop)
    lo = (tile-left)//noise.HOP
    hi = min(lo+TILE//noise.HOP, len(frames))
    result = np.empty((hi-lo, noise.N//2+1), 'f')
    for start, stop, mask in noise._mask(levels, noop):
        a, b = max(lo,start), min(hi,stop)
        if b>a:
            result[a-lo:b-lo] = mask[a-start:b-start]
    return result


def filtered_block(key, start, stop, db):
    # Include complete Hann windows around both boundaries.
    left = max(0, start-2*noise.N)
    pcm, _ = read(key, left, stop+2*noise.N)
    def batches(count):
        pos = 0
        while pos<count:
            sample = left + pos*noise.HOP
            tile = sample//TILE*TILE
            i = (sample-tile)//noise.HOP
            block = masks(key, tile)
            size = min(count-pos, len(block)-i)
            if size <= 0:
                raise ValueError('Analyse spectrale incomplète.')
            yield pos, pos+size, block[i:i+size]
            pos += size
    return noise.denoise(pcm, db, noop, batches=batches)[:, start-left:stop-left].copy()


# Render on the song's sample grid, independent of HTTP requests, the playback
# clock, loop bounds and seek positions. Every tile has the same DSP history
# in live playback and export. Extra samples cover lookahead and the transition.
STEP = 4 * GRID
JOIN = 3072
LOOKAHEAD = 6144
FADE = (.5 - .5*np.cos(np.pi*(np.arange(JOIN)+.5)/JOIN)).astype('f')


@lru_cache(maxsize=24)
def _clean(key, db, pos):
    # The denoiser precedes the whole rack. Reuse its overlapping history
    # across tiles and slider edits, keeping at most 9 MiB of stereo PCM.
    block = filtered_block(key, pos, pos+STEP, db)
    block.flags.writeable = False
    return block


class _TileTraces(Traces):
    """Skip the detector warmup in the charts and in the HTTP response."""
    def __init__(self, first):
        super().__init__()
        self.first = first
        self.skip = first // 1024  # Resonance STFT hop

    def gain(self, name, reduction):
        super().gain(name, reduction[self.first // mastering.fx.HOP:])

    def difference(self, name, before, after):
        super().difference(name, before[:, self.first:], after[:, self.first:])

    def resonance(self, reduction):
        n = min(self.skip, len(reduction))
        self.skip -= n
        if n < len(reduction):
            super().resonance(reduction[n:])


@lru_cache(maxsize=12)
def levels(key):
    return mastering.measure(read(key)[0])


def settings(key, chain):
    # The optional target sets a single gain from the original recording.
    # It must never measure a processed passage or recalculate gain on export.
    rack = dict(chain.rack or {})
    target = rack.pop('target', None)
    if not (chain.denoising and chain.db) and not chain._sections and not rack and target is None:
        return None
    gain = 1.
    if target is not None:
        source_lufs = levels(key)['lufs']
        if source_lufs is not None:
            gain = 10 ** ((target - source_lufs)/20)
    return json.dumps([chain.db if chain.denoising else 0, chain.eq, rack, gain],
                      sort_keys=True, separators=(',', ':'))


def _settling(a1, a2):
    """Samples for a biquad's slowest pole to decay by 18 time constants."""
    # Denominator 1 + a1 z^-1 + a2 z^-2. Complex conjugates share a radius.
    delta = a1*a1 - 4*a2
    radius = math.sqrt(a2) if delta < 0 else (abs(a1) + math.sqrt(delta)) / 2
    return math.ceil(-18 / math.log(radius)) if radius else 0


@lru_cache(maxsize=32)
def _timing(spec):
    """Keep enough detector history even after a seek or a parameter edit.

    At 1 kHz each follower forgets its initial value exponentially. Allow
    twelve time constants for gain reduction in dB. The linear detectors
    need extra history before taking the log at thresholds down to -60 dB.
    Round up on the common STFT/control grid, never on a request boundary.
    """
    _, eq, rack, _ = json.loads(spec)
    active, _ = mastering.fx.validate(rack)
    # A narrow bass boost can ring for seconds. Use the actual cascade
    # coefficients, including the gain dependence of a peaking filter.
    warmup = sum(_settling(*sos[-2:]) for sos in mastering.filters(eq, RATE))
    prefix = 0 if warmup <= 2 * GRID else GRID * math.ceil(warmup / GRID)
    band_margin = 0
    history_ms = 512
    linear = []
    dynamic = active.get('dynamic')
    if dynamic and dynamic['depth'] and dynamic['ratio'] != 1:
        linear.append(dynamic)
        # mastering_fx._dynamic runs its bandpass in both directions. The
        # backwards pass must also settle before reaching the crossfade.
        w = math.tau * dynamic['freq'] / RATE
        alpha = math.sin(w) / (2 * dynamic['q'])
        span = _settling(-2*math.cos(w)/(1+alpha), (1-alpha)/(1+alpha))
        if span > LOOKAHEAD:
            band_margin = GRID * math.ceil(span / GRID)
    multi = active.get('multiband')
    if multi and multi['dryWet']:
        linear.extend(multi[name] for name in mastering.fx.BANDS if name in multi)
    for band in linear:
        if band['ratio'] != 1:
            history_ms = max(history_ms, 16 * max(band['attack'], band['release']))
    glue = active.get('glue')
    if glue and glue['dryWet'] and glue['ratio'] != 1:
        release = 350 if glue['autoRelease'] else glue['release']
        history_ms = max(history_ms, 12 * max(glue['attack'], release))
    if 'limiter' in active:
        history_ms = max(history_ms, 12 * active['limiter']['release'])
    history = GRID * math.ceil(history_ms * RATE / (1000 * GRID)) + band_margin
    # Amortize unusually long release times over more output samples.
    step = STEP if history <= 2 * STEP else 2 * STEP
    return history, step, LOOKAHEAD + band_margin, prefix


@lru_cache(maxsize=16)
def _tile(key, spec, start):
    db, eq, rack, gain = json.loads(spec)
    history, step, lookahead, prefix = _timing(spec)
    left = max(0, start - history)
    begin = max(0, left - prefix)
    src, _ = read(key, begin, start + step + JOIN + lookahead)
    first = start-left
    traces = _TileTraces(first)
    if db:
        clean = np.empty_like(src)
        stop = begin + src.shape[1]
        for pos in range(begin//STEP*STEP, stop, STEP):
            a, b = max(pos,begin), min(pos+STEP,stop)
            clean[:, a-begin:b-begin] = _clean(key, db, pos)[:, a-pos:b-pos]
        traces.difference('denoise', src[:, left-begin:], clean[:, left-begin:])
        src = clean
    if begin < left:
        # Prime only the EQ. Do not send its extra history through the
        # compressors, spectral processors or oversampled limiter.
        src = mastering.equalize(src, mastering.filters(eq, RATE), noop)[:, left-begin:]
        eq = None
    chain = mastering.Chain(False, False, 0, eq=eq, rack=rack)
    out, _ = chain.render(src, check=noop, progress=noop, hissy_filter=None,
                          traces=traces, monitor_gain=gain)
    pcm = out[:, first:first+step+JOIN].copy()
    pcm.flags.writeable = False
    return pcm, dict(start=start, left=start, traces=traces.payload())


def _range(key, spec, start, stop, display_start=None):
    if spec is None:
        return read(key, start, stop if display_start is not None else None)[0], []
    result = np.empty((2, stop-start), 'f')
    views = []
    _, step, _, _ = _timing(spec)
    for pos in range(start//step*step, stop, step):
        pcm, trace = _tile(key, spec, pos)
        a, b = max(pos,start), min(pos+step,stop)
        result[:, a-start:b-start] = pcm[:, a-pos:b-pos]
        if display_start is not None and b > display_start:
            views.append(trace)
        # Interpolate just the difference. Equal samples (including bypass)
        # stay bit-identical even inside the join, regardless of seek offset.
        end = min(b, pos+JOIN)
        if pos and a < end:
            prev, _ = _tile(key, spec, pos-step)
            old = prev[:, step+a-pos:step+end-pos]
            dest = result[:, a-start:end-start]
            dest[:] = old + (dest-old)*FADE[a-pos:end-pos]
    return result, views


def preview(key, chain, start, frames):
    total = levels(key)['frames']
    if (type(start) is not int or not 0 <= start < total or type(frames) is not int
            or not 1 <= frames <= 2*RATE):
        raise ValueError('Fenêtre d’écoute invalide.')
    stop = min(total, start+frames)
    # Each reading uses the preceding 400 ms on the rendered timeline, plus
    # 125 ms to prime the K filter. At the start of the song hold the first
    # available window. A loop or seek never injects artificial silence.
    window = min(total, RATE*2//5)
    head = max(0, start - window - RATE//8)
    pcm, views = _range(key, settings(key, chain), head, max(stop, window), start)
    out = pcm[:, start-head:stop-head]
    weighted = signal.sosfilt(K_WEIGHT, pcm, axis=1)
    energy = np.sum(weighted**2, axis=0)
    cumulative = np.r_[0., np.cumsum(energy)]
    ends = np.maximum(window, np.arange(start, stop, RATE//10)) - head
    means = (cumulative[ends]-cumulative[ends-window])/window
    momentary = (-.691+10*np.log10(np.maximum(1e-12,means))).round(1).tolist()
    return out, dict(start=start, views=views, momentary=momentary)


def render(key, chain):
    frames = levels(key)['frames']
    output, _ = _range(key, settings(key, chain), 0, frames)
    if source(key[0]) != key:
        raise ValueError('La source a changé pendant le mastering.')
    stats = mastering.measure(output)
    if chain.rack and 'limiter' in chain.rack:
        # Meter the final samples, without a second limiter or gain adjustment.
        peak = float(mastering.fx.peak_envelope(output, noop).max())
        stats['truePeak'] = 20*math.log10(peak) if peak else None
    return output, stats
