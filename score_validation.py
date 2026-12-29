"""Common Flash guide validation for generation, transcription and resume."""
import re

# Flash emits named Vocal/Ins staves. A melody-only transcription may
# omit a staff, but cannot replace the full guide cache.
_FLASH_KEY=re.compile(r'(?:[A-G][#b♯♭]?\s*(?:maj(?:or)?|m(?:in(?:or)?)?|ion(?:ian)?|aeo(?:lian)?|dor(?:ian)?|phr(?:ygian)?|lyd(?:ian)?|mix(?:olydian)?|loc(?:rian)?)?|none|HP)(?=\s|$)',re.I)
_INVALID_MUSIC=re.compile(r'[^A-Ga-gzZxXyHLMOPSTuv~.0-9\s|:\[\]{}()^_=,\'/<>+&\\!*-]')


def _music_syntax(segment):
    if _INVALID_MUSIC.search(segment) or re.search(r'[/A-Ga-gzZxX,\x27\]]0+(?!\d)',segment):
        return False
    # Keep repeat endings, double bars and chords distinct.
    plain=re.sub(r'\|\]|\[\||\[\d+(?:[,-]\d+)*','',segment)
    plain=re.sub(r"\[(?:\s*[\^_=]*[A-Ga-g][,']*[0-9/]*-?)+\s*\]",'',plain)
    plain=re.sub(r"\{/?(?:[\^_=]*[A-Ga-g][,']*[0-9/]*-?\s*)+\}",'',plain)
    return not re.search(r'[\[\]{}!+]',plain)


def _field(kind,value):
    value=value.strip()
    if kind=='K':
        return bool(_FLASH_KEY.match(value))
    if kind=='L':
        return bool(re.fullmatch(r'[1-9]\d*\s*/\s*[1-9]\d*',value))
    # Keep header and inline fields consistent with validField in the editor.
    if kind=='M':
        return bool(re.fullmatch(r'(?:C\|?|none|(?:[1-9]\d*(?:\s*\+\s*[1-9]\d*)*|\(\s*[1-9]\d*(?:\s*\+\s*[1-9]\d*)*\s*\))\s*/\s*[1-9]\d*)',value,re.ASCII|re.I))
    if kind=='Q':
        return bool(re.fullmatch(r'(?:(?:C(?:[1-9]\d*)?|[1-9]\d*\s*/\s*[1-9]\d*(?:\s+[1-9]\d*\s*/\s*[1-9]\d*)*)\s*=\s*)?(?:[1-9]\d*(?:\.\d+)?|0\.0*[1-9]\d*)',value,re.ASCII|re.I))
    return True


def _flash_score(text,melody=False,*,roles=None):
    """Match the editor's Flash format guard, including wired ABC inputs."""
    if not isinstance(text,str) or len(text)>262144:
        return False
    tunes=0
    body=False
    voice=first=None
    written=set() if roles is None else roles
    for raw in text.removeprefix('\ufeff').splitlines():
        line=re.sub(r'"[^"]*"|%.*$','',raw).strip()
        if not line:
            continue
        if re.match(r'^[KLMQ]:',line) and not _field(line[0],line[2:]):
            return False
        if line.startswith('X:'):
            tunes+=1
            if body or tunes>1:
                return False
        if line.startswith('V:'):
            voice=line[2:].strip().split(maxsplit=1)
            if not voice or voice[0] not in ('Vocal','Ins'):
                return False
            voice=voice[0]
            first=first or voice
            continue
        if line.startswith('K:'):
            if not body:
                body=True
                voice=first
        if not body or re.match(r'^[a-zA-Z]:(?![|:])',line):
            continue
        if any(not _field(k,v) for k,v in re.findall(r'\[([KLMQ]):([^\]]*)\]',line)):
            return False
        music=re.sub(r'![^!]*!|\+[^+]*\+|\[[A-UW-Za-z]:[^\]]*\]','',line)
        for segment in re.split(r'(?=\[V:)',music):
            change=re.match(r'^\[V:\s*([^\s\]]+)[^\]]*\]',segment)
            if change:
                voice=change[1]
                if voice not in ('Vocal','Ins'):
                    return False
                segment=segment[change.end():]
            if not _music_syntax(segment):
                return False
            if re.search('[A-Ga-gzZxX]',segment):
                if not voice:
                    return False
                written.add(voice)
    return body and (len(written)==2 or (melody and len(written)==1))


class ScoreError(ValueError):
    pass


def _require_flash_score(text):
    roles=set()
    if _flash_score(text,True,roles=roles):
        if len(roles)==2:
            return
        missing=next(iter({'Vocal','Ins'}-roles))
        raise ScoreError(f'Partition Flash incomplète · portée {missing} manquante ou vide.')
    raise ScoreError('ABC incompatible. Il faut une seule partition Flash avec les deux voix « Vocal » et « Ins ».')
