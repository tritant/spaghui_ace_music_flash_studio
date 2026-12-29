"""Description and original lyrics belong to one imported audio file."""
import json
from pathlib import Path
import tempfile


def is_upload(src):
    settings=src.parent/'settings.json'
    return not (src.name in ('master.wav','preview.wav') and settings.is_file() and not settings.is_symlink())


def sanitized(data):
    if not isinstance(data,dict):
        raise ValueError('Texte du morceau incorrect.')
    caption,lyrics=data.get('caption',''),data.get('lyrics','')
    if not isinstance(caption,str) or not isinstance(lyrics,str) or len(caption)+len(lyrics)>4000:
        raise ValueError('Description et paroles du morceau limitées à 4 000 caractères au total.')
    return dict(caption=caption,lyrics=lyrics)


def load(src):
    p=src.with_suffix('.text4')
    if p.is_symlink() or not p.is_file():
        return sanitized({})
    if p.stat().st_size>32768:
        raise ValueError('Texte du morceau trop long.')
    return sanitized(json.loads(p.read_text('utf8')))


def save(src,data):
    data=sanitized(data)
    p=src.with_suffix('.text4')
    tmp=None
    try:
        with tempfile.NamedTemporaryFile('w',dir=p.parent,delete=False,encoding='utf8') as out:
            tmp=Path(out.name)
            json.dump(data,out,ensure_ascii=False)
        tmp.replace(p)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return data


def tags(data,root):
    """Use Flash's upload fields when they exist. Ignore unreadable metadata."""
    import re
    import subprocess
    from .provision import ffmpeg
    try:
        # Only the header is needed. No external files or protocols may be opened.
        cmd=[ffmpeg(root,lambda *_:None),'-v','error','-nostdin','-protocol_whitelist','pipe',
             '-i','pipe:0','-map_metadata','0','-f','ffmetadata','pipe:1']
        output=subprocess.run(cmd,input=data[:4*1024*1024],capture_output=True,timeout=5).stdout
        raw=output.decode('utf8',errors='replace').replace('\r\n','\n')
        info={}
        for line in re.split(r'(?<!\\)\n',raw):
            if line.startswith('['):
                break
            key,_,value=line.partition('=')
            key=key.lower().strip().split('-')[0]
            if key in ('title','lyrics','unsyncedlyrics','comment','description'):
                info[key]=re.sub(r'\\(.)',r'\1',value,flags=re.S).strip()
        caption=info.get('comment') or info.get('description','')
        lyrics=info.get('lyrics') or info.get('unsyncedlyrics','')
        return info.get('title','')[:100],sanitized(dict(caption=caption,lyrics=lyrics))
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):
        return '',{}
