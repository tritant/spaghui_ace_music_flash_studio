"""Adapt Refined events to the pinned SheetSage2 Flash notation writer.

Runs only inside the private transcription process. All time values are
seconds in the original audio, independent of the selected rhythm tracker.
"""
from bisect import bisect_left
from importlib import import_module
import math
from statistics import median

import numpy as np


def _head_beats(result):
    # HeadBeats counts pulses in denominator units. Its first detected pulse
    # need not be a downbeat, and a final incomplete bar counts only its tail.
    times = list(map(float, result['beats']))
    bars = result['bars']
    if not bars or not times:
        raise ValueError('HeadBeats · aucune mesure détectée.')
    rows = []
    for i, bar in enumerate(bars):
        start = bisect_left(times, float(bar['start']) - 1e-6)
        if start >= len(times) or abs(times[start] - bar['start']) > 1e-6:
            raise ValueError('HeadBeats · premier temps absent de la grille.')
        count, unit = int(bar['beats']), int(bar['unit'])
        if count < 1:
            raise ValueError('HeadBeats · mesure vide.')
        if i == 0:
            rows.extend([t, 1 + (j - start) % count, count, unit]
                        for j, t in enumerate(times[:start]))
        if start != len(rows) or start + count > len(times):
            raise ValueError('HeadBeats · mesures et pulsations incohérentes.')
        numerator = count
        if i and i == len(bars) - 1 and unit == rows[-1][3]:
            numerator = max(count, rows[-1][2])
        rows.extend([times[start + j], j + 1, numerator, unit] for j in range(count))
    if len(rows) != len(times):
        raise ValueError('HeadBeats · pulsations hors mesure.')
    return rows


def _grid(rows, duration, division, first_note, warnings):
    times = [r[0] for r in rows]
    if len(rows) < 2 or not all(math.isfinite(t) for t in times) or any(
            t >= u for t, u in zip(times, times[1:])):
        raise ValueError('Refined · grille rythmique absente ou invalide.')
    opening = median(np.diff(times[:9]))
    period = median(np.diff(times[-9:]))
    if min(opening, period) < 0.01:
        raise ValueError('Refined · pulsation invalide.')
    # HeadMelody can hear a pickup before the tracker's first pulse. Extend
    # only if the early notes would be clipped, keeping every measured time.
    t, beat, count, unit = rows[0]
    if t - first_note > opening / (2 * division):
        length = max(1, round((t - first_note) / opening))
        lead = [[t - k * opening, 1 + (beat - 1 - k) % count, count, unit]
                for k in range(length, 0, -1)]
        lead[0][0] = max(0., min(first_note, lead[0][0]))
        rows[:0] = lead
        warnings.append('Refined · grille prolongée pour les notes avant la première pulsation.')
    # The notation writer consumes the final pulse as an exclusive boundary.
    while rows[-1][0] < duration - 1e-6:
        t, beat, count, unit = rows[-1]
        rows.append([t + period, beat % count + 1, count, unit])
    times = np.asarray([r[0] for r in rows])
    # Use the formatter's actual local subdivision, including tempo changes.
    ticks = np.linspace(times[:-1], times[1:], division, endpoint=False, axis=1)
    return np.append(ticks.ravel(), times[-1])


def _predictions(model, events, notes, duration):
    if notes is None:
        source = ((e['time'], n['end_time'], n) for e in events for n in e['values'].get('melody', ()))
    else:
        source = ((n['start'], n['end'], n) for n in notes)
    raw = [[max(0., float(a)), min(duration, float(b)), int(n['pitch']), int(n['track'])]
           for a, b, n in source if b > a and a < duration and b > 0]
    clean, warnings = model.notation_notes(raw)
    if not clean:
        source_name = 'HeadMelody' if notes is not None else 'Refined'
        raise ValueError(f'{source_name} · aucune note exploitable détectée.')
    return clean, warnings


def _melody(model, clean, ticks, edges, warnings):
    # The new beat grid can quantize two onsets to the same slot. Preserve
    # the longer note per voice, and give very short notes one available slot.
    selected = {}
    for a, b, pitch, track in clean:
        start, end = edges.searchsorted([a, b])
        if start >= len(edges):
            continue
        key = (track, start)
        if key not in selected or b - a > selected[key][0]:
            selected[key] = (b - a, [a, b if end > start else ticks[start + 1], pitch, track])
    if len(clean) > len(selected):
        warnings.append(f'Refined · {len(clean) - len(selected)} notes non représentables sur la grille.')
    if not selected:
        raise ValueError('Refined · aucune note sur la grille.')
    return model._midi(sorted(v[1] for v in selected.values()))


def _chords(model, chords, keys):
    # SheetSage2's spelling table knows the basic chord qualities. Spell the
    # root on that basis only, restoring every original tension and inversion.
    bases = []
    for a, b, label in chords:
        root, sep, desc = label.partition(':')
        quality = desc.split('/')[0].split('(')[0]
        bases.append([a, b, root + ':' + ('maj' if quality == '5' else quality) if sep else label])
    spelled = model.correct_chord_rows(bases, keys)
    return [[a, b, root.partition(':')[0] + ''.join(label.partition(':')[1:])]
            for (a, b, root), (_, _, label) in zip(spelled, chords)]


def convert(model, events, duration, melody_only=False, *, bars=None, notes=None):
    """Return (ABC, diagnostics) using exports_sheetsage2 and the selected heads."""
    from sheetsage2_refined.theory import QUALITIES, chord_to_mir_eval
    notation = import_module('.notation_sheetsage2', model.__package__)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Refined · durée audio invalide.')
    beats = model.rhythm_rows(events) if bars is None else _head_beats(bars)
    clean, warnings = _predictions(model, events, notes, duration)
    ticks = _grid(beats, duration, notation.SUBBEAT_DIVISION, clean[0][0], warnings)
    edges = (ticks[:-1] + ticks[1:]) / 2
    midi = _melody(model, clean, ticks, edges, warnings)

    def intervals(field):
        return [[max(a, ticks[0]), min(b, ticks[-1]), value]
                for a, b, value in model.interval_rows(events, field, duration)
                if edges.searchsorted(b) > edges.searchsorted(a)]

    keys = [[a, b, model.normalize_key_name(key)] for a, b, key in intervals('key') if key != 'N']
    if not keys:
        raise ValueError('Refined · aucune tonalité détectée.')
    chords = [] if melody_only else _chords(model, intervals('chord'), keys)
    # Keep SheetSage2's established spellings where available. Extend the
    # isolated writer for Refined's full chord vocabulary for this call only.
    original = notation._QUALITY_TO_ABC
    qualities = original.copy()
    for quality in QUALITIES:
        descriptor = chord_to_mir_eval(0, quality, 0).partition(':')[2]
        symbol = '(b5)' if quality == '-5' else quality.replace('M7', 'maj7').replace('-5', 'b5')
        qualities.setdefault(descriptor, symbol)
    notation._QUALITY_TO_ABC = qualities
    try:
        abc, score = model.generate_abc_from_data(
            midi, beats, chords, keys, intervals('structure'), melody_only=melody_only)
    finally:
        notation._QUALITY_TO_ABC = original
    return abc, warnings + score.diagnostics
