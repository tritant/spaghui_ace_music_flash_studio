"""Reconcile the cover inputs before planning and keep both encoders in sync."""
import re

import yaml


def score_lf(abc):
    """Keep the ABC sent to Flash independent of the editor and OS."""
    return abc.replace('\r\n', '\n').replace('\r', '\n') if abc else abc


# Restrict stripping to chord symbols in music, preserving voice labels,
# quoted text, inline fields and end-of-line comments on imported guides.
_ABC_TOKEN=re.compile(r'%[^\n]*|\[[A-Za-z]:[^\]\n]*\]|"(?:\\.|[^"\\\n])*"')
_CHORD=re.compile(r'(?:N\.?C\.?|[A-G][#♯b♭]?(?:maj|min|dim|aug|sus|add|omit|no|alt|[mM0-9+()°øΔ#♯b♭,\-]|/[0-9])*(?:/[A-G][#♯b♭]?)?)')


def melody_guide(abc):
    def strip(match):
        token=match[0]
        return '' if token.startswith('"') and _CHORD.fullmatch(token[1:-1].strip()) else token
    return ''.join(line if re.match(r'^\s*[A-Za-z]:(?![|:])',line) else _ABC_TOKEN.sub(strip,line)
                   for line in abc.splitlines(keepends=True))


def score_fields(abc):
    """Use the final, transposed score. Flash expresses tempo in quarter notes."""
    fields={}
    header={}
    for line in abc.splitlines():
        if line[:2] in ('M:','Q:','K:'):
            header[line[0]]=line[2:].partition('%')[0].strip()
        if 'K' in header:
            break
    key=re.fullmatch(r'([A-G])([b#♭♯]?)\s*(m|min|minor|maj|major)?',header.get('K',''))
    if key:
        root=key[1]+key[2].replace('b','♭').replace('♯','#')
        fields['keyscale']=root+(' minor' if key[3] in ('m','min','minor') else ' major')
    metre=re.fullmatch(r'(\d{1,2})\s*/\s*\d{1,2}',header.get('M',''))
    if metre:
        fields['timesignature']=int(metre[1])
    tempo=re.fullmatch(r'(?:(\d{1,3})/(\d{1,3})\s*=\s*)?(\d{1,4}(?:\.\d+)?)',header.get('Q',''))
    if tempo and int(tempo[2] or 1)>0:
        bpm=float(tempo[3])*4*int(tempo[1] or 1)/int(tempo[2] or 4)
        if bpm>0: fields['bpm']=int(bpm) if bpm.is_integer() else round(bpm,1)
    return fields


def has_words(lyrics):
    return bool(re.sub(r'\[[^\]]*\]','',lyrics).strip())


def normalized(lyrics):
    text='\n'.join(line.strip().strip('\ufeff\u200b').strip() for line in lyrics.splitlines()).strip()
    return text if has_words(text) else '[Instrumental]'


def language_code(value):
    first=str(value or '').split(',')[0].strip().lower()
    if first in ('zxx','und','n/a','nan','none','null','unknown','auto',''): return ''
    first={'english':'en','french':'fr','français':'fr','anglais':'en'}.get(first,first)
    return first if re.fullmatch('[a-z]{2,3}',first) else ''


def prepare(cfg,abc):
    # Keep Composer and ASR settings out of a fresh cover. An explicit custom
    # plan remains available, including overrides of the score's metadata.
    custom=cfg.get('coverPlan') is True
    if not custom:
        for name in ('plan','caption','bpm','keyscale','timesignature'):
            cfg.pop(name,None)
    cfg['lyrics']=normalized(cfg['lyrics'])
    sung=not cfg.get('instrumental') and has_words(cfg['lyrics'])
    lang=str(cfg.get('coverLanguage') or '') if sung else ''
    code=language_code(lang)
    if lang.strip() and not code and lang.strip().lower()!='auto':
        raise ValueError('Langue des paroles incorrecte. Indique en, fr ou un autre code de langue.')
    cfg['language']=code if sung else 'zxx'
    # Studio removes the original words. ACE uses the supplied notation
    # through its last bar line, including any intervening ABC fields.
    if cfg.get('coverMethod')!='ace':
        abc=re.sub(r'(?m)^[ \t]*[wW]:[^\n]*(?:\n|$)','',abc)
    abc=abc.strip()+'\n'
    cfg['coverFormat']=1
    return abc


def ace_guide(cfg, abc, seconds, *, from_audio):
    """Cover only. Adapted from ACE Music v0.4.3 options.py, cover/transpose.py
    and src/web/app.js. ACE Music contributors, Apache-2.0 (LICENSE_ACE.txt).
    The Studio's editor and the source take always keep the original score.
    """
    from .composer import score_metas
    from .composer_style_lm import given_score
    from .score_validation import _require_flash_score
    from .transpose import _lines_by_voice, _TOKEN
    if cfg.get('melody'):
        # Like score_chords=false, remove chord names after transposition.
        lines=[]
        for line, music, _ in _lines_by_voice(abc):
            if music:
                body, sep, comment=line.partition('%')
                line=_TOKEN.sub(lambda m: '' if re.match(r'"[A-G]',m['quote'] or '') else m[0],body)
                line+=sep+comment
            lines.append(line)
        abc='\n'.join(lines)
    bpm=cfg.get('bpm')
    own=score_metas(abc).get('bpm')
    # Same complete-bar boundary and tempo conversion as the ACE Style path.
    try:
        abc=given_score(abc,bpm)
    except ValueError as exc:
        raise ValueError('Reprise ACE · '+str(exc).removeprefix('Style · ')) from exc
    _require_flash_score(abc)
    if from_audio and not float(cfg.get('duration') or 0):
        seconds=round(seconds,2)
        if own and str(bpm or '').strip():
            seconds=min(600,max(1,round(seconds*own/float(bpm),2)))
    if not .08<=seconds<=600:
        raise ValueError('Reprise ACE · durée requise entre 0,08 et 600 secondes.')
    return abc,seconds


def code_count(seconds):
    """Round to the nearest 40 ms, including decimal values just below an integer tick."""
    import math
    return math.floor(float(seconds)*25+.5)


def meter_value(value):
    match=re.fullmatch(r'(\d{1,4})(?:\.0+|\s*/\s*([1-9]\d{0,3}))?',str(value).strip())
    if not match or not int(match[1]):
        raise ValueError('Mesure incorrecte. Exemple : 4/4.')
    return int(match[1])


def constraints(cfg,abc,seconds):
    fields=score_fields(abc)
    fields['duration']=seconds
    for name in ('bpm','keyscale','timesignature','language'):
        value=cfg.get(name)
        if value is not None and str(value).strip():
            value=str(value).strip()
            if name=='timesignature':
                value=meter_value(value)
            elif name=='bpm':
                if not re.fullmatch(r'\d{1,4}(?:\.\d+)?',value):
                    raise ValueError('Tempo et temps par mesure doivent être numériques.')
                value=float(value)
                if value.is_integer(): value=int(value)
            elif '\n' in value or '\r' in value:
                raise ValueError('Une valeur du plan occupe plusieurs lignes.')
            fields[name]=value
    return fields


ORDER=('bpm','caption','duration','keyscale','language','timesignature')


def literal(value):
    if isinstance(value,(int,float)): return format(value,'.15g')
    # This also quotes YAML booleans such as the language code "no".
    return yaml.safe_dump({'v':value},allow_unicode=True,width=100000).strip()[3:]


def next_prefix(plan,expected):
    """Continue planning at the first incorrect field, preserving the earlier text."""
    lines=plan.splitlines(keepends=True)
    for i,name in enumerate(ORDER):
        if name not in expected: continue
        target=name+': '+literal(expected[name])+'\n'
        pos=next((j for j,s in enumerate(lines) if s.startswith(name+':')),None)
        if pos is not None and lines[pos].strip()==target.strip(): continue
        if pos is None:
            pos=next((j for j,s in enumerate(lines) if s.startswith('</think>') or
                      s.partition(':')[0] in ORDER[i+1:]),len(lines))
        return ''.join(lines[:pos])+target
    return None


def finish(fields,cfg,tokens):
    forced=tokens['cover_fields']
    fields.update(forced)
    if cfg.get('caption'): fields['caption']=cfg['caption']
    if not has_words(tokens['lyrics']):
        fields['language']='zxx'
    else:
        lang=language_code(fields.get('language'))
        if not lang:
            words=set(re.findall(r"[^\W\d_]+",re.sub(r'\[[^\]]*\]','',tokens['lyrics']).casefold()))
            fr=len(words & set('je le la les des moi mon dans un une de tu nous pour que et suis est pas sur en'.split()))
            en=len(words & set('the my to you is are i was it in and of that for me on where with this through'.split()))
            if max(fr,en)>=2 and fr!=en: lang='fr' if fr>en else 'en'
        if not lang:
            # Do not send an instrumental tag to the music LM while the DiT
            # receives a different language. Require a code on ambiguous input.
            raise ValueError('Flash ne reconnaît pas la langue des paroles. Renseigne « Langue du chant » dans Cover (en, fr…).')
        fields['language']=lang
    # Preserve the trained single-line caption and numeric metre layout.
    description=fields.get('caption')
    if not isinstance(description,str) or description.lower().strip() in ('','n/a','none','null'):
        description=tokens['caption']
    fields['caption']=' '.join(description.split())
    fields['duration']=tokens['duration']
    body='\n'.join(key+': '+literal(fields[key]) for key in ORDER if fields.get(key) is not None)
    return '<think>\n'+body+'\n</think>'
