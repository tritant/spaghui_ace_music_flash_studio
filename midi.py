"""Read the notes of a Standard MIDI File: what transcription models write, for the piano roll.

Times follow the file's tempo map and come out in seconds. Each track, channel and program
becomes one part, named after its track name or General MIDI program; channel 10 is drums.
"""

from bisect import bisect_right
from collections import deque
from heapq import heappush, heappop
import math
import struct

PROGRAMS = (
    "Piano", "Chromatic percussion", "Organ", "Guitar", "Bass", "Strings", "Ensemble", "Brass",
    "Reed", "Pipe", "Synth lead", "Synth pad", "Synth effects", "Ethnic", "Percussive", "Sound effects",
)
MAX_EVENTS = 2_000_000
# Non-commercial sequencer metadata. Players ignoring it still get standard
# notes on distinct channels/ports. Studio can restore the logical part.
_LANE = b"\x7dACE-LANE\x01"


def _require(data, offset, length=1):
    if offset + length > len(data):
        raise ValueError("Fichier MIDI tronqué ou longueur de bloc incorrecte.")


def _number(data, offset):
    """A variable-length quantity and the offset after it."""
    value = 0
    for _ in range(4):
        _require(data, offset)
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, offset
    raise ValueError("Invalid MIDI variable-length number")


def _chunks(data):
    offset = 0
    while offset < len(data):
        _require(data, offset, 8)
        kind, size = struct.unpack(">4sI", data[offset : offset + 8])
        _require(data, offset + 8, size)
        yield kind, data[offset + 8 : offset + 8 + size]
        offset += 8 + size


def read(data, limit=200_000):
    """{"parts": [{"name", "program", "drums", "notes": [[start, end, pitch, velocity], ...]}], "duration"}."""
    chunks = list(_chunks(bytes(data)))
    if not chunks or chunks[0][0] != b"MThd" or len(chunks[0][1]) < 6:
        raise ValueError("Not a Standard MIDI File")
    fmt, count, division = struct.unpack(">HHH", chunks[0][1][:6])
    if not division or not count or count != sum(kind == b"MTrk" for kind, _ in chunks[1:]):
        raise ValueError("Nombre de pistes ou division MIDI incorrecte.")
    if fmt not in (0, 1) or (fmt == 0 and count != 1):
        raise ValueError("Format MIDI non pris en charge.")
    if division & 0x8000:
        raise ValueError("SMPTE-timed MIDI files are not supported")
    tracks = []
    lanes = {}
    programs = {}
    tempos = [(0, 500000)]
    meter = None
    events = 0
    for kind, body in chunks[1:]:
        if kind != b"MTrk":
            continue
        port = 0
        tick, offset, status, name, items = 0, 0, 0, "", []
        while offset < len(body):
            delta, offset = _number(body, offset)
            tick += delta
            events += 1
            if events > MAX_EVENTS:
                raise ValueError("MIDI file has too many events")
            _require(body, offset)
            byte = body[offset]
            if byte & 0x80:
                status, offset = byte, offset + 1
            elif not status:
                raise ValueError("MIDI running status without a status byte")
            if status == 0xFF:
                _require(body, offset)
                meta = body[offset]
                length, offset = _number(body, offset + 1)
                _require(body, offset, length)
                payload = body[offset : offset + length]
                offset += length
                if meta == 0x21 and length == 1:
                    port = payload[0]
                elif meta == 0x51 and length == 3:
                    tempos.append((tick, int.from_bytes(payload, "big")))
                elif meta == 0x58 and tick == 0 and length == 4 and 0 < payload[0] <= 32 and payload[1] <= 4:
                    meter = f"{payload[0]}/{1 << payload[1]}"
                elif meta == 0x03 and not name:
                    name = payload.decode("utf-8", "replace").strip()[:64]
                elif meta == 0x7F and tick == 0 and length == len(_LANE)+2 and payload.startswith(_LANE):
                    target = int.from_bytes(payload[-2:], "big")
                    if 0 < target < len(tracks) and target not in lanes:
                        lanes[len(tracks)] = target
                elif meta == 0x2F:
                    break
                status = 0
            elif status in (0xF0, 0xF7):
                length, offset = _number(body, offset)
                _require(body, offset, length)
                offset += length
                status = 0
            else:
                high, channel = status & 0xF0, status & 0x0F
                size = 1 if high in (0xC0, 0xD0) else 2
                _require(body, offset, size)
                values = body[offset : offset + size]
                if high == 0xF0 or any(v > 127 for v in values):
                    raise ValueError("Événement MIDI incorrect.")
                offset += size
                if high == 0xC0:
                    programs.setdefault((port, channel), []).append((tick, len(tracks), events, values[0]))
                elif high in (0x80, 0x90):
                    items.append((tick, events, port, high, channel, *values))
        tracks.append((name, items))
    # Last event wins at each tick. Store quarter-note positions, independent
    # of the file division, and use an indexed clock for long tempo maps.
    tempo_map = []
    for tick, us in sorted(dict(tempos).items()):
        if not us:
            raise ValueError("Tempo MIDI nul.")
        if not tempo_map or us != tempo_map[-1][1]:
            tempo_map.append([tick / division, us])
    beats, starts, rates = _clock(tempo_map)

    def seconds(tick):
        beat = tick / division
        i = bisect_right(beats, beat) - 1
        return starts[i] + (beat - beats[i]) * rates[i]

    # Type 1 can put program changes in a separate control track.
    # Resolve them by port and channel at note-on. At the same tick, apply
    # control tracks first while retaining the written order within a track.
    for changes in programs.values():
        changes.sort()

    def program_at(port, channel, tick, index, order):
        changes = programs.get((port, channel), ())
        pos = bisect_right(changes, (tick, index, order)) - 1
        if pos >= 0 and changes[pos][:2] == (tick, index):
            return changes[pos][3]
        other = bisect_right(changes, (tick, len(tracks))) - 1
        if other >= 0 and changes[other][0] == tick and changes[other][1] != index:
            return changes[other][3]
        return changes[pos][3] if pos >= 0 else 0

    parts, primary = {}, {}
    for index, (name, items) in enumerate(tracks):
        sounding = {}
        for tick, order, port, high, channel, pitch, velocity in items:
            key = (port, channel, pitch)
            if high == 0x90 and velocity:
                program = program_at(port, channel, tick, index, order)
                sounding.setdefault(key, deque()).append((tick, velocity, program))
            elif sounding.get(key):
                begin, loudness, program = sounding[key].popleft()
                dest = (index, port, channel, program)
                if index in lanes:
                    dest = primary.get((lanes[index], name, program, channel == 9), dest)
                else:
                    primary[index, name, program, channel == 9] = dest
                part = parts.setdefault(dest, {"name": name, "notes": []})
                if len(part["notes"]) >= limit:
                    raise ValueError(f"Plus de {limit} notes dans une partie MIDI. Import annulé.")
                part["notes"].append([round(seconds(begin), 4), round(seconds(tick), 4), pitch, loudness])
    result = []
    for (index, port, channel, program), part in sorted(parts.items()):
        drums = channel == 9
        label = part["name"] or ("Drums" if drums else PROGRAMS[program // 8])
        notes = sorted(n for n in part["notes"] if n[1] > n[0])
        if notes:
            result.append({"name": label, "program": program, "drums": drums, "notes": notes})
    duration = max((n[1] for part in result for n in part["notes"]), default=0.0)
    return {"parts": result, "duration": round(duration, 4), "tracks": count,
            "tempo": round(60e6 / tempo_map[0][1], 3), "tempoMap": tempo_map, **({"meter": meter} if meter else {})}


def _clock(tempo_map):
    beats, starts, rates = [], [], []
    for beat, us in tempo_map:
        if (not math.isfinite(beat) or (beat <= beats[-1] if beats else beat != 0)
                or type(us) is not int or not 1 <= us <= 0xFFFFFF):
            raise ValueError("Carte de tempo MIDI invalide.")
        starts.append(starts[-1] + (beat - beats[-1]) * rates[-1] if beats else 0.0)
        beats.append(beat)
        rates.append(us / 1e6)
    return beats, starts, rates


def _vlq(value):
    if not 0 <= value <= 0x0FFFFFFF:
        raise ValueError("Intervalle MIDI hors limites.")
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def write(parts, tempo=120.0, division=480, *, tempo_map=None, meter=None):
    """Use extra channels for overlapping unisons, with a shared tempo track."""
    tempo_map = tempo_map or [(0, round(60e6 / tempo))]
    beats, starts, rates = _clock(tempo_map)

    def to_tick(seconds):
        i = bisect_right(starts, seconds) - 1
        return round((beats[i] + (seconds - starts[i]) / rates[i]) * division)

    clock = bytearray()
    if meter is not None:
        top, bottom = map(int, meter.split("/"))
        if not 1 <= top <= 32 or bottom not in (1, 2, 4, 8, 16):
            raise ValueError("Mesure MIDI invalide.")
        clocks = 36 if bottom == 8 and top % 3 == 0 else 24
        clock += bytes((0, 0xFF, 0x58, 4, top, bottom.bit_length() - 1, clocks, 8))
    last = 0
    for beat, us in tempo_map:
        tick = round(beat * division)
        clock += _vlq(tick - last) + b"\xff\x51\x03" + us.to_bytes(3, "big")
        last = tick
    tracks = [bytes(clock) + b"\x00\xff\x2f\x00"]
    melodic = drums = 0
    for part in parts:
        # MIDI note-off has no note ID. Assign overlapping attacks of
        # the same pitch to different lanes after rounding to ticks.
        primary = len(tracks)
        lanes, busy, quantized = [[]], {}, []
        for start, end, pitch, *rest in part["notes"]:
            first = to_tick(start)
            last = max(first + 1, to_tick(end))
            quantized.append((first, last, pitch, int(rest[0]) if rest else 100))
        for first, last, pitch, velocity in sorted(quantized):
            heap = busy.setdefault(pitch, [])
            lane = heappop(heap)[1] if heap and heap[0][0] <= first else len(heap)
            heappush(heap, (last, lane))
            if lane == len(lanes):
                lanes.append([])
            lanes[lane].append((first, last, pitch, velocity))
        for lane, notes in enumerate(lanes):
            if part.get("drums"):
                port, channel = drums, 9
                drums += 1
            else:
                port, channel = divmod(melodic, 15)
                if channel >= 9:
                    channel += 1
                melodic += 1
            if port > 127:
                raise ValueError("Les 128 ports de sortie MIDI sont occupés.")
            events = []
            for first, last, pitch, velocity in notes:
                events.append((first, 1, 0x90 | channel, pitch, max(1, min(127, velocity))))
                events.append((last, 0, 0x80 | channel, pitch, 0))
            events.sort()
            name = part.get("name", "").encode("utf-8")[:64]
            body = bytearray(b"\x00\xff\x03" + _vlq(len(name)) + name)
            if lane:
                tag = _LANE + primary.to_bytes(2, "big")
                body += b"\x00\xff\x7f" + _vlq(len(tag)) + tag
            if port:
                body += bytes([0, 0xFF, 0x21, 1, port])
            body += bytes([0, 0xC0 | channel, int(part.get("program", 0)) & 0x7F])
            last = 0
            for tick, _, status, pitch, velocity in events:
                body += _vlq(tick - last) + bytes([status, pitch & 0x7F, velocity])
                last = tick
            body += b"\x00\xff\x2f\x00"
            tracks.append(bytes(body))
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), division)
    return header + b"".join(b"MTrk" + struct.pack(">I", len(t)) + t for t in tracks)


def merge(pieces):
    """Parts of several transcriptions of consecutive windows: [(offset seconds, read result)]."""
    merged = {}
    for offset, result in pieces:
        for part in result["parts"]:
            key = (part["name"], part["program"], part["drums"])
            target = merged.setdefault(key, {**part, "notes": []})
            target["notes"].extend([[round(s + offset, 4), round(e + offset, 4), *rest] for s, e, *rest in part["notes"]])
    parts = list(merged.values())
    duration = max((n[1] for part in parts for n in part["notes"]), default=0.0)
    return {"parts": parts, "duration": round(duration, 4), "tracks": len(parts)}


# General MIDI voices: choir aahs, voice oohs, synth voice and the "voice" lead.
VOICE_PROGRAMS = {52, 53, 54, 85}
VOICE_NAMES = ("voice", "vocal", "sing", "choir")


def voice_parts(parts):
    """The parts of a vocal track's transcription that are the voice.

    Multi-instrument transcribers hear more than one instrument in a voice: on a rapped
    vocal, dettato wrote a voice part, a harp part that repeats it at the wrong pitch,
    and drums on the consonants. Drum parts go; of several pitched parts, those named or
    programmed as a voice stay, or else the busiest one.
    """
    pitched = [part for part in parts if not part.get("drums")]
    if len(pitched) <= 1:
        return pitched
    voices = [
        part for part in pitched
        if part.get("program") in VOICE_PROGRAMS or any(word in part.get("name", "").lower() for word in VOICE_NAMES)
    ]
    return voices or [max(pitched, key=lambda part: len(part["notes"]))]


def sung(parts, voiced, rate=100):
    """The notes of `parts` that sound mostly where `voiced` (one flag per 1/rate s) is set."""
    kept = []
    for part in parts:
        notes = []
        for note in part["notes"]:
            begin = int(note[0] * rate)
            frames = voiced[begin : max(int(note[1] * rate), begin + 1)]
            if len(frames) and frames.mean() >= 0.5:
                notes.append(note)
        if notes:
            kept.append({**part, "notes": notes})
    return kept
