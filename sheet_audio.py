"""Listening master for SheetSage2, Cover and Composer. Never modify the source.
Adapted 2026-12-23 from acemusic/audio_output.py, ACE Music V1 Flash v0.4.0,
Copyright ACE Music contributors, Apache-2.0. See LICENSE_ACE.txt.
"""
import numpy as np
from scipy.signal import resample_poly, sosfilt

RATE = 48000
BLOCK = RATE * 4
HOP = RATE // 10
TARGET_LUFS = -16.0
# BS.1770 K-weighting, at the decoder's fixed 48 kHz sample rate.
K_WEIGHT = np.array(
    [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585],
        [1, -2, 1, 1, -1.99004745483398, 0.99007225036621],
    ]
)
# 4x Hann-windowed sinc (width 32, rolloff 0.95), the resampler of the accepted listening export.
_phase = np.arange(-135, 136) * (0.95 / 4)
FIR = (np.sinc(_phase) * np.cos(np.clip(_phase, -32, 32) * np.pi / 64) ** 2 * (0.95 / 4)).astype(np.float32)
CONTEXT = 70  # Combined lookahead of the two resamplers, in original samples.
# PCM is normalized around +/-1. Leave even very loud material alone, but prevent
# a decoder blow-up from determining the loudness of an otherwise healthy song.
MAX_PCM = 32.0
MAX_GAP = RATE // 10


def _listening_samples(audio, start, end):
    """Bridge isolated corrupt samples without changing the recording or the other channel."""
    samples = audio[start:end]
    if np.all(np.abs(samples) <= MAX_PCM):
        return samples

    # Look past both ends of a request so a seek or block boundary never becomes
    # an interpolation endpoint. Only the damaged path needs the extra context.
    left = max(0, start - MAX_GAP - 1)
    right = min(len(audio), end + MAX_GAP + 1)
    context = audio[left:right]
    result = samples.copy()
    for channel in range(samples.shape[1]):
        signal = context[:, channel]
        # The inverted comparison also catches NaN and infinities.
        invalid = ~(np.abs(signal) <= MAX_PCM)
        edges = np.flatnonzero(np.diff(invalid, prepend=False, append=False))
        for first, stop in edges.reshape(-1, 2):
            begin = max(start, left + first)
            finish = min(end, left + stop)
            if begin >= finish:
                continue
            if stop - first > MAX_GAP or (first == 0 and stop == len(signal)):
                raise ValueError(
                    f"Corrupt decoder PCM at {(left + first) / RATE:.4f}–{(left + stop) / RATE:.4f} s "
                    f"(channel {channel + 1})"
                )
            before = signal[first - 1] if first else 0.0
            after = signal[stop] if stop < len(signal) else 0.0
            result[begin - start : finish - start, channel] = np.interp(
                np.arange(begin, finish), [left + first - 1, left + stop], [before, after]
            )
    return result


def integrated_lufs(audio, check):
    """Return gated stereo loudness, or None when no block clears the absolute gate."""
    if not len(audio):
        return None
    energies = []
    state = np.zeros((2, 2, 2))
    for start in range(0, len(audio), BLOCK):
        check()
        samples = _listening_samples(audio, start, min(start + BLOCK, len(audio)))
        filtered, state = sosfilt(K_WEIGHT, samples, axis=0, zi=state)
        power = np.square(filtered).sum(axis=1)
        if len(audio) < 4 * HOP:
            power = np.pad(power, (0, 4 * HOP - len(power)))
        hops = len(power) // HOP
        energies.extend(power[: hops * HOP].reshape(hops, HOP).mean(axis=1))
    blocks = np.convolve(energies, np.full(4, 0.25), mode="valid")
    audible = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if not audible.size:
        return None
    gated = audible[audible >= audible.mean() * 0.1]
    return float(-0.691 + 10 * np.log10(gated.mean()))


def track_gain(audio, check, *, target=TARGET_LUFS):
    """Keep the original level when integrated loudness is undefined."""
    loudness = integrated_lufs(audio, check)
    return 1.0 if loudness is None else 10 ** ((target - loudness) / 20)


def soft_clip(audio):
    """Apply the audition's oversampled exponential knee, then bound output samples."""
    if not len(audio):
        return audio
    up = resample_poly(audio, 4, 1, axis=0, window=FIR)
    threshold = 10 ** (-0.01 / 20)
    knee = 10 ** (-2 / 20)
    room = threshold - knee
    mag = np.abs(up)
    above = mag > knee
    up[above] = np.sign(up[above]) * (threshold - room * np.exp(-(mag[above] - knee) / room))
    return resample_poly(up, 1, 4, axis=0, window=FIR).clip(-1, 1)


def processed_range(audio, start, end, gain):
    """Include both filter tails so separate output ranges share a continuous waveform."""
    left = max(0, start - CONTEXT)
    samples = _listening_samples(audio, left, min(len(audio), end + CONTEXT)) * np.float32(gain)
    return soft_clip(samples)[start - left : end - left]



def prepare(audio, path, check, *, limited=False):
    """The isolated SheetSage2 runtime writes these samples to 24-bit FLAC."""
    gain = 1.0 if limited else track_gain(audio, check)
    with path.open('wb') as stream:
        for start in range(0, len(audio), BLOCK):
            check()
            stop = min(start + BLOCK, len(audio))
            # A Studio PCM24 master already went through this chain once.
            samples = audio[start:stop] if limited else processed_range(audio, start, stop, gain)
            samples.astype('<f4', copy=False).tofile(stream)
    return gain

def write_listening(audio, path, check):
    """Write the Flash listening WAV to a temporary file before publication."""
    import wave
    gain = track_gain(audio, check)
    with wave.open(str(path), 'wb') as output:
        output.setparams((2, 3, RATE, 0, 'NONE', 'not compressed'))
        for start in range(0, len(audio), BLOCK):
            check()
            chunk = processed_range(audio, start, min(start + BLOCK, len(audio)), gain)
            ints = np.rint(chunk * 8388608).clip(-8388608, 8388607).astype('<i4')
            output.writeframesraw(np.ascontiguousarray(ints).view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
    return gain
