"""Adaptive stereo spectral reduction for the 48 kHz Variation master."""
import numpy as np
from scipy import fft, ndimage as nd, signal


N = 2048
HOP = 512
BATCH = 384


def _ramp(values, low, high):
    t = np.clip((values - low) / (high - low), 0., 1.)
    return t * t * (3 - 2 * t)


def _background(levels, half, percentile, check):
    """Interpolate sparse percentile estimates over overlapping neighborhoods."""
    count = len(levels)
    points = np.arange(0, count, 8)
    if points[-1] != count - 1:
        points = np.append(points, count - 1)
    padded = np.pad(levels, ((half, half), (0, 0)), mode='reflect')
    anchors = []
    for pos in points:
        if pos % 256 == 0:
            check()
        anchors.append(np.percentile(padded[pos:pos + 2 * half + 1:2], percentile, axis=0))
    frames = np.arange(count)
    return np.stack([np.interp(frames, points, band) for band in np.array(anchors).T], axis=1).astype('f')


def _mask(levels, check):
    # One logarithmic power estimate and gain for both channels.
    freq = fft.rfftfreq(N, 1 / 48000)
    bins = np.floor(np.log2((freq + 320) / 320) * 10).astype(int)
    starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
    widths = np.diff(np.r_[starts, len(freq)])
    centers = starts + (widths - 1) / 2
    indices = np.arange(len(freq))
    left = np.clip(np.searchsorted(centers, indices) - 1, 0, len(centers) - 2)
    blend = ((indices - centers[left]) / (centers[left + 1] - centers[left])).clip(0, 1).astype('f')

    def expand(bands):
        return bands[:, left] * (1 - blend) + bands[:, left + 1] * blend

    blur = nd.gaussian_filter
    bands = np.add.reduceat(levels, starts, axis=1) / widths.astype('f')[None]
    smooth = blur(bands, (1.15, .60))
    floor = blur(.75 * _background(smooth, 78, 23, check) +
                 .25 * _background(smooth, 250, 22, check), (6, .8))
    mask = 1 - _ramp(smooth - floor, 1., 15.)
    onset = nd.maximum_filter1d(blur(bands, (.65, .85)) -
                                np.roll(blur(bands, (2., .85)), 5, axis=0), size=7, axis=0)
    onset[:8] = np.maximum(onset[:8], 5)
    mask *= 1 - .88 * _ramp(onset, 3, 14)
    local = blur(bands, (1.6, 1.30))
    weight = np.interp(freq, [0, 80, 200, 500, 1000, 2200, 4000, 7000, 10000, 16000, 20000, 22000, 24000],
                       [0, .015, .075, .19, .34, .52, .70, .90, 1, 1, 1, 1, 1]).astype('f')
    # Protect narrow harmonics. Each block includes both Gaussian filter tails.
    for i in range(0, len(levels), BATCH):
        check()
        end = min(i + BATCH, len(levels))
        first = max(0, i - 16)
        region = slice(first, end + 16)
        peaks = blur(levels[region], (1.55, .65)) - expand(local[region])
        ridge = _ramp(nd.maximum_filter1d(peaks, size=3, axis=1), 3., 13.)
        reduction = blur(expand(mask[region]) * (1 - .96 * ridge), (1.50, 1.3))
        yield i, end, np.clip(reduction[i - first:end - first] * weight, 0, 1)


def frames_for(x):
    padded = np.pad(x, ((N // 2, N // 2 + (-len(x)) % HOP), (0, 0)), mode='reflect')
    return np.lib.stride_tricks.sliding_window_view(padded, N, axis=0)[::HOP]


def analyse(frames, window, check):
    levels = np.empty((len(frames), N // 2 + 1), dtype='f')
    for i in range(0, len(frames), BATCH):
        check()
        z = fft.rfft(frames[i:i + BATCH] * window, axis=-1, workers=3)
        power = (z.real ** 2 + z.imag ** 2).mean(axis=1)
        levels[i:i + BATCH] = 10 * np.log10(np.maximum(power, 1e-22))

    return levels


def denoise(audio, db, check, *, batches=None):
    """Return channel-first float32 PCM without changing the source or its length."""
    if not db:
        return audio
    check()
    x = audio.T
    window = signal.windows.hann(N, sym=False).astype('f')
    frames = frames_for(x)
    if batches is None:
        chunks = _mask(analyse(frames, window, check), check)
    else:
        chunks = batches(len(frames))

    # Reconstruct only the residual with weighted overlap-add.
    residual = np.zeros(((len(frames)-1)*HOP+N, 2), 'f')
    norm = np.zeros(len(residual), 'f')
    square = window * window
    for pos in range(0, len(frames) * HOP, HOP):
        norm[pos:pos + N] += square
    for i, end, mask in chunks:
        spectrum = fft.rfft(frames[i:end] * window, axis=-1, workers=3)
        # Match the audition files, including repeated 3 dB steps.
        step = np.exp(np.float32(-3 * np.log(10) / 20) * mask)
        whole, fraction = divmod(db, 3)
        ratio = np.ones_like(step)
        for _ in range(int(whole)):
            ratio *= step
        if fraction:
            ratio *= np.exp(np.float32(-fraction * np.log(10) / 20) * mask)
        removed = fft.irfft(spectrum * (1 - ratio[:, None, :]), axis=-1, workers=3) * window
        for k in range(N // HOP):
            start = (i + k) * HOP
            group = removed[k::N // HOP]
            residual[start:start + len(group) * N] += group.transpose(0, 2, 1).reshape(-1, 2)
    check()
    valid = slice(N // 2, N // 2 + len(x))
    return np.ascontiguousarray((x - residual[valid] / norm[valid, None]).T)
