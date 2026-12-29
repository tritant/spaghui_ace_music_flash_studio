# Adapted from ACE Music V1 Flash v0.4.1 (abb4b7d), ACE Music contributors.
# Apache-2.0, see LICENSE_ACE.txt. Modified 2026-12-26 for Studio DEV26.
"""Replace part of a finished song: coordinates, joins and the files a replacement needs.

``[start, end)`` of the source becomes ``frames`` new frames, so one operation replaces a section
(``frames`` equal to its length), inserts music (``start == end``) and cuts a part out
(``frames == 0``). The language model writes the new music tokens after the kept ones, and the
tokens after the section stay. The DiT then renders the new frames in one pass with up to
``CONTEXT`` kept frames on each side. It also renders ``MARGIN`` frames of the kept music next to
each join again, which blends the two. All other audio is the source's own samples.
"""

from dataclasses import dataclass
import re

import numpy as np

CONTEXT, FRAME_RATE, SAMPLES_PER_FRAME = 256, 25, 1920

MARGIN = 16  # frames rendered again on each side of the section, as Timeline's redo
FADE = 960  # samples (20 ms) from the source's audio to the decoder's at the outer edge of a margin


@dataclass(frozen=True)
class Section:
    """Frame positions in the source (``start``, ``end``, ``total``) and the new length ``frames``."""

    start: int
    end: int
    frames: int
    total: int

    @classmethod
    def at(cls, seconds: float, until: float, length: float | None, total: int, limit: int):
        """The section between two times. Positions fall on pairs of frames, the DiT's patches."""
        for value in (seconds, until, length or 0):
            if not np.isfinite(value) or value < 0:
                raise ValueError("Les temps doivent être positifs ou nuls.")
        duration = total / FRAME_RATE
        if seconds > until:
            raise ValueError("La fin précède le début.")
        if until > duration + 0.08:
            raise ValueError(f"Fin hors du morceau de {duration:.2f} s.")

        def pair(value):
            # The end of a song of odd length counts as a whole position.
            return total if value >= duration - 0.02 else min(round(value * FRAME_RATE / 2) * 2, total)

        start, end = pair(seconds), pair(until)
        frames = end - start if length is None else round(length * FRAME_RATE / 2) * 2
        if start == end and not frames:
            raise ValueError("Sélectionne au moins 80 ms ou indique la durée à insérer.")
        if frames and not start:
            # The model writes forwards: an opening made without the song sounds like another song.
            raise ValueError("Flash a besoin de musique avant le passage. Décale le début ou choisis Couper.")
        if not start + frames + total - end:
            raise ValueError("La coupe supprimerait le morceau entier.")
        if total - end + start + frames > limit:
            raise ValueError(f"La durée dépasserait {limit // FRAME_RATE} s.")
        if start % 2:
            # Only the end of the song can be odd: music added there starts at the pair before it.
            start -= 1
            frames += 1
        return cls(start, end, frames, total)

    @property
    def before(self):
        """Frames of the margin before the section."""
        return 0 if self.cut_edge else min(MARGIN, self.start)

    @property
    def after(self):
        """Frames of the margin after the section."""
        return 0 if self.cut_edge else min(MARGIN, self.total - self.end)

    @property
    def cut_edge(self):
        """A part cut from the start or the end of the song leaves no join to render."""
        return not self.frames and (self.start == 0 or self.end == self.total)

    def files(self, latent: np.ndarray, pcm: np.ndarray) -> dict:
        """What the source has to provide after the section and at the first join."""
        kept = (self.start - self.before) * SAMPLES_PER_FRAME
        rest = (self.end + self.after) * SAMPLES_PER_FRAME
        return {
            "latent": latent[self.end :],
            "head": pcm[kept : kept + FADE],
            "lead": pcm[rest - FADE : rest] if self.after else pcm[:0],
            "rest": pcm[rest:],
        }


def render_plan(section: dict, latent: np.ndarray, after: np.ndarray) -> dict:
    """The one DiT window of a replacement, from the kept latents before and after it."""
    start, frames = section["start"], section["frames"]
    begin = max(0, start - CONTEXT)
    tail = after[:CONTEXT]
    return {
        "begin": begin,
        "end": start + frames + len(tail),
        "reference": latent[begin:start],
        "tail": tail,
    }


def join(section: dict, decoded: np.ndarray, begin: int, files: dict) -> np.ndarray:
    """The decoder's audio between the kept parts, faded into the source's own at both edges."""
    first = (section["start"] - section["before"] - begin) * SAMPLES_PER_FRAME
    last = (section["start"] + section["frames"] + section["after"] - begin) * SAMPLES_PER_FRAME
    audio = decoded[first:last].astype(np.float32, copy=True)
    if len(audio) != last-first:
        raise ValueError("Décodage de la sélection incomplet.")
    rise = np.linspace(0, 1, FADE, dtype=np.float32)[:, None]
    if section["before"]:
        audio[:FADE] = audio[:FADE] * rise + files["head"] * (1 - rise)
    if len(files["lead"]) == FADE:  # a recording can end inside its last frame
        audio[-FADE:] = audio[-FADE:] * (1 - rise) + files["lead"] * rise
    return audio


def soften(pcm: np.ndarray, *, start: bool) -> np.ndarray:
    """A short fade where a cut made a new start or end of the song."""
    pcm = np.array(pcm, dtype=np.float32)
    size = min(FADE, len(pcm))
    if size:
        rise = np.linspace(0, 1, size, dtype=np.float32)[:, None]
        if start:
            pcm[:size] *= rise
        else:
            pcm[-size:] *= rise[::-1]
    return pcm


_BIDI_AND_BOM_STRIP = "\ufeff\u200b\u200c\u200d\u200e\u200f\u061c\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"


def _strip_line_marks(line: str) -> str:
    return line.strip().strip(_BIDI_AND_BOM_STRIP).strip()


def is_instrumental_lyric(value: str) -> bool:
    text = str(value or "")
    if not _strip_line_marks(text):
        return True
    for line in text.splitlines():
        stripped = _strip_line_marks(line)
        if not stripped:
            continue
        if re.fullmatch(r"\[\s*\*\s*\]", stripped):
            continue
        if re.fullmatch(r"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+", stripped):
            continue
        return False
    return True


def line_after_edit(old: str, new: str) -> int | None:
    """The number, from 1, of the line of ``new`` that follows its last changed line.

    One more than there are lines when nothing follows. None when no line changed, and when the
    first changed one begins a verse: a model that has read what follows then plays on through the
    break before the verse and leaves the new words out.
    """
    before, after = ([_strip_line_marks(line) for line in text.splitlines()] for text in (old, new))
    if before == after:
        return None
    kept = 0
    while kept < min(len(before), len(after)) and before[-1 - kept] == after[-1 - kept]:
        kept += 1
    changed = len(after) - kept
    same = 0
    while same < min(changed, len(before)) and before[same] == after[same]:
        same += 1
    first = next((i for i in range(same, changed) if not is_instrumental_lyric(after[i])), None)
    if first is not None and (first == 0 or is_instrumental_lyric(after[first - 1])):
        return None
    return changed + 1


def lyrics_around_section(lyrics: str, next_line: int) -> str:
    """The lyrics with the lines that follow a section first, and the section's own lines last."""
    lines = lyrics.splitlines()
    split = max(0, min(next_line - 1, len(lines)))
    # The heading of the next verse goes with it.
    while 0 < split < len(lines) and is_instrumental_lyric(lines[split - 1]):
        split -= 1
    parts = ("\n".join(part).strip() for part in (lines[split:], lines[:split]))
    return "\n\n".join(part for part in parts if part)


