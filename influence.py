"""Audio conditioning for Cover and Composer. No file paths or URLs from workflow JSON."""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from studio_log import log

from . import audio, provision
from .language import MUSIC_START, VOCAB, INSTRUCTION
from .layers import rotary_positions

WEIGHTS = json.loads(Path(__file__).with_name('influence.json').read_text('utf8'))


def selection(cfg, source_key, lookup):
    # The caller selects the active tab’s settings before resolving any files.
    strength = float(cfg.get('influence',0))
    if not 0 <= strength <= 100:
        raise ValueError('Influence audio attendue entre 0 et 100 %.')
    # Workflows can be queued without opening the editor. Keep legacy units.
    strength = min(strength, 10.0)
    if not strength:
        return None
    key = cfg.get('influenceSrc')
    if key == '@source':
        key = source_key
    if not key:
        raise ValueError('Choisis une référence d’influence ou règle l’influence sur 0 %.')
    try:
        path = lookup(key)
    except ValueError as exc:
        raise ValueError('Référence d’influence introuvable. Choisis un autre audio ou règle l’influence sur 0 %.') from exc
    if cfg.get('influenceFull') is True:
        start, length = 0, None
    else:
        start = float(cfg.get('influenceStart',0))
        length = float(cfg.get('influenceSeconds',30))
        if not (0 <= start < audio.LIMIT/audio.RATE and math.isfinite(length) and length >= 1):
            raise ValueError('Choisis un début valide et au moins une seconde pour la référence B.')
        start = round(start*audio.RATE)
        length = round(min(length,audio.LIMIT/audio.RATE)*audio.RATE)
    return path, start, length, bool(cfg.get('influenceNoVocals')), strength


def prepare(selection, root, model, progress):
    if not selection:
        return None
    path, start, length, strip, strength = selection
    # Copy only the requested excerpt; release the WAV mmap before inference.
    end = None if length is None else start+length
    samples = audio.read(path)[:,start:end].copy(order='C')
    if samples.shape[-1] < audio.RATE or not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-6:
        raise ValueError('Extrait d’influence vide, silencieux ou inférieur à une seconde. Déplace son début.')
    frames = math.ceil(samples.shape[-1]/1920)
    stamp = model.stat()
    digest = hashlib.sha256(samples.data)
    digest.update(str(('v1',strip,model.name,stamp.st_size,stamp.st_mtime_ns)).encode())
    signature = digest.hexdigest()
    # One bounded cache per recording/stem. Keep it out of the media listing.
    cache = path.with_suffix('.ref4')
    result = dict(path=cache, signature=signature, strength=strength)
    if not cache.is_symlink() and cache.is_file() and cache.stat().st_size <= 256+7*frames:
        try:
            item = json.loads(cache.read_text('ascii'))
            codes = item['codes']
            if (item['signature']==signature and isinstance(codes,list) and len(codes)==frames
                    and all(type(v) is int and 0<=v<32768 for v in codes)):
                progress(f'Influence · cache · {len(codes)} codes')
                return dict(result,codes=codes)
        except (ValueError,TypeError,KeyError,OSError):
            pass
    if strip:
        progress('Influence · retrait du chant par HDemucs')
        weights = provision.demucs(root,progress)
        mix = np.zeros_like(samples)
        for name, stem in audio.demucs(samples,weights,progress):
            if name != 'vocals':
                mix += stem
        samples = mix
        if not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-6:
            raise ValueError('Aucun accompagnement audible après séparation de la référence.')
    latents,paths=encode_samples(samples,root,progress)
    return dict(result,latents=latents,paths=paths)


def encode_samples(samples,root,progress,*,codes=True,label='Influence'):
    frames=math.ceil(samples.shape[-1]/1920)
    name='ace_spec_encoder_v2.safetensors'
    specs=WEIGHTS if codes else {name:WEIGHTS[name]}
    folder = root/'influence'
    with provision.locked(root,progress):
        paths = provision.weights(folder, specs, progress)
    from .ace_spec_encoder_v2 import AceSpecEncoderV2
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    progress(f'{label} · AceSpecV2 · {frames/25:.2f} s')
    with torch.inference_mode():
        enc = AceSpecEncoderV2.from_pretrained(paths['ace_spec_encoder_v2.safetensors'],device=device)
        windows = 1+max(0,math.ceil((frames-128)/96))
        done = 0
        def track(*_):
            nonlocal done
            done += 1
            if windows>8 and (done==1 or done%8==0 or done==windows):
                progress('Influence · analyse de B' if label=='Influence' else 'Édition · encodage',done,windows)
            else:
                progress('')
        handle = enc.register_forward_pre_hook(track)
        try:
            latents = enc.encode_track(torch.from_numpy(samples),window_frames=128,stride_frames=96,device=device)
        finally:
            handle.remove()
    if latents.shape != (frames,128) or not torch.isfinite(latents).all():
        raise ValueError('Encodage de la référence audio invalide.')
    return latents,paths


class AdaptedLinear(nn.Module):
    """Residual only. Works with an opaque ConvRot base as well as nn.Linear."""
    def __init__(self, base, a, b):
        super().__init__()
        self.base, self.a, self.b = base, a, b

    def forward(self,x):
        return self.base(x) + F.linear(F.linear(x,self.a),self.b)*(64/self.a.shape[0])


@contextmanager
def listening(lm,paths,device,dtype):
    # LoRA keys index physical layers, including the eight shared layers only once.
    state = load_file(str(paths['flash-audiotok-lm-lora.safetensors']))
    restore = []
    try:
        for key in state:
            if not key.endswith('/A'):
                continue
            block, section, leaf, _ = key.split('/')
            parent = getattr(lm.layers[int(block)],section)
            old = getattr(parent,leaf)
            a,b = state[key], state[key[:-1]+'B']
            if (b.shape[0],a.shape[1]) != tuple(old.weight.shape) or a.shape[0]!=b.shape[1]:
                raise ValueError('Dimensions du LoRA de tokenisation audio incompatibles avec Flash.')
            restore.append((parent,leaf,old))
            setattr(parent,leaf,AdaptedLinear(old,a.to(device,dtype),b.to(device,dtype)))
        if len(restore)!=150:
            raise ValueError('LoRA de tokenisation audio incomplet.')
        yield
    finally:
        for parent,leaf,old in reversed(restore):
            setattr(parent,leaf,old)


# HoppouAI reads up to 200 s per window, with the last one anchored at EOF.
WINDOW, STRIDE = 5000, 4000


def window_starts(frames):
    last = max(0,frames-WINDOW)
    return [*range(0,last,STRIDE), last]


def merge_windows(latents,read,progress,label='Influence · lecture musicale'):
    starts = window_starts(len(latents))
    if len(starts)==1:
        return read(latents)
    total = weights = None
    for i,start in enumerate(starts,1):
        progress(label,i,len(starts))
        chunk = read(latents[start:start+WINDOW])
        if total is None:
            total = chunk.new_zeros((len(latents),chunk.size(-1)))
            weights = chunk.new_zeros((len(latents),1))
            idx = torch.arange(WINDOW,device=chunk.device,dtype=chunk.dtype)
            ramp = torch.minimum(idx+1,WINDOW-idx).clamp_max(400)[:,None]
        # The same linear head reads every window. Averaging the normalized
        # hidden vectors before projection gives the same argmax as averaging
        # log probabilities (log-softmax subtracts a row-wise constant).
        total[start:start+WINDOW].addcmul_(chunk,ramp)
        weights[start:start+WINDOW].add_(ramp)
        del chunk
    return total.div_(weights)


# Editing protocol adapted from ACE Music v0.4.1 audio_prompt and audio_tokenizer.
def audio_prompt(caption,lyrics):
    fields=[]
    for title,value in (('Caption',caption),('Lyric',lyrics)):
        if value.strip():
            fields.append(f'# {title}\n{value.strip()}\n')
    return '\n'.join([*fields,'# Audio\n'])


def edit_votes(latents,read,table,progress,label):
    # Only the overlap votes survive from one window to the next.
    starts=window_starts(len(latents))
    tokens=torch.empty(len(latents),dtype=torch.int32)
    carry=None
    for i,start in enumerate(starts):
        progress('')
        hidden=read(latents[start:start+WINDOW])
        if not torch.isfinite(hidden).all():
            raise ValueError('Le LM a produit un encodage audio non fini.')
        count=len(hidden)
        votes=torch.log_softmax(hidden @ table.T,-1)
        pos=torch.arange(count,device=hidden.device,dtype=torch.float32)
        votes.mul_(torch.minimum(pos+1,count-pos).clamp_max(400)[:,None])
        if carry is not None:
            votes[:len(carry)].add_(carry)
            carry=None
        done=starts[i+1]-start if i+1<len(starts) else count
        tokens[start:start+done]=votes[:done].argmax(-1).int().cpu()
        if done<count:
            carry=votes[done:].clone()
        del votes,hidden
        progress(label,i+1,len(starts))
    return tokens.tolist()


def listen(lm,tok,ref,device,dtype,progress):
    """HoppouAI LM audio-tokenizer protocol, native Flash layers, fixed depth 2."""
    label=ref.get('label','Influence')+' · lecture musicale'
    progress(label)
    paths = ref['paths']
    p = load_file(str(paths['flash-audiotok-lm-projector.safetensors']), device=str(device))
    def embed(text):
        return lm.embed_tokens(torch.tensor(tok.encode(text,add_special_tokens=False).ids,device=device))
    body=audio_prompt(ref.get('caption',''),ref.get('lyrics','')) if ref.get('edit') else '# Audio\n'
    header = embed(f'<|im_start|>system\n# Instruction\n{INSTRUCTION}<|im_end|>\n<|im_start|>user\n{body}')
    tail = embed('<|im_end|>\n<|im_start|>assistant\n\n')
    if ref.get('edit') and len(header)+len(tail)+2*min(WINDOW,len(ref['latents']))>24576:
        raise ValueError('Le texte du morceau dépasse le contexte du modèle de lecture audio.')
    layers = list(lm.layers[:16])+list(lm.layers[8:])
    def read(latents):
        z = (latents.to(device) - p['mean']) / p['std']
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            for i in (0,2,4):
                z = F.linear(z,p[f'net.{i}.weight'],p[f'net.{i}.bias'])
                if i<4:
                    z = F.gelu(z)
        rows = z.to(dtype)
        x = torch.cat((header,rows,tail,rows+p['slot'].to(dtype)))[None]
        freqs = rotary_positions(x.size(1),device)
        raw = lm.hidden(x,layers,[None]*len(layers),0,freqs,check=lambda:progress(''))
        return lm.norm(raw[0,-len(rows):]).float()
    with listening(lm,paths,device,dtype):
        if ref.get('edit'):
            table=lm.embed_tokens.weight[MUSIC_START:VOCAB].float()
            return edit_votes(ref['latents'],read,table,progress,label)
        hidden = merge_windows(ref['latents'],read,progress,label)
    table = lm.embed_tokens.weight[MUSIC_START:VOCAB].float()
    chunks = []
    for h in hidden.split(256):
        progress('')
        chunks.append(F.linear(h,table).argmax(-1))
    if not torch.isfinite(hidden).all():
        raise ValueError('Le LM a produit une référence non finie.')
    return torch.cat(chunks).cpu().tolist()


def tokens(lm,tok,ref,device,dtype,progress):
    if 'codes' not in ref:
        codes = listen(lm,tok,ref,device,dtype,progress)
        ref['codes'] = codes
        ref.pop('latents')
        path = ref['path']
        tmp = None
        try:
            with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='ascii') as fp:
                tmp = Path(fp.name)
                json.dump(dict(signature=ref['signature'],codes=codes),fp)
            tmp.replace(path)
        except OSError as exc:
            log.warning('ACE Music · cache influence indisponible · %s',exc)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
    progress(f"Influence · {ref['strength']*10:g} % · {len(ref['codes'])} codes")
    return ref['codes']
