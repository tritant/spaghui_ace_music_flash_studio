"""Style references for Composer and Cover.

Adapted 2026-12-29 from ACE Music V1 Flash v0.4.3, acemusic/reference.py,
lm/contract.py and backend/pytorch/{audio_tokenizer,lm_transformers}.py.
Copyright ACE Music contributors, Apache-2.0, see LICENSE_ACE.txt.
The Studio uses its native MS2 reader, BF16 checkpoint and per-take files.
"""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from . import audio


FPS = 25
FRAME = audio.RATE // FPS
HOP = audio.RATE // 100
FADE = audio.RATE // 50
SECONDS, SHORTEST, SILENCE_FRAMES = 20, 3, 26
MAX_FRAMES = SECONDS * FPS + SILENCE_FRAMES
PLACEMENTS = ('slot', 'turn', 'both')
CAPTION = 'A song'


def window(samples, start=None):
    """Interleaved stereo. Match ACE's 10 ms power scan and paired 25 Hz boundaries."""
    if len(samples) < SHORTEST * audio.RATE:
        raise ValueError('Style · il faut au moins trois secondes de référence.')
    count = len(samples) // HOP
    power = np.square(samples[:count * HOP], dtype=np.float32).reshape(count, -1).mean(axis=1)
    level = 10 * np.log10(power + 1e-12)
    if not np.isfinite(level).all() or not (level > max(np.percentile(level, 90) - 25, -60)).any():
        raise ValueError('Style · la référence est silencieuse ou invalide.')
    length = SECONDS * 100
    begin = 0
    if start is not None:
        if not math.isfinite(start) or not 0 <= start <= len(samples) / audio.RATE or int(start * 100) > count - SHORTEST * 100:
            raise ValueError('Style · place le début au moins trois secondes avant la fin.')
        begin = int(start * 100)
    elif count > length:
        integral = np.concatenate([[0], np.cumsum(10 ** (level / 10))])
        begin = int(np.argmax(integral[length:] - integral[:-length]))
    end = min(begin + length, count)
    first = begin * HOP // FRAME
    last = min(-(-end * HOP // FRAME), first + SECONDS * FPS, len(samples) // FRAME)
    last -= (last - first) % 2
    return first * FRAME, last * FRAME


def clip(samples, begin, end):
    passage = np.array(samples[begin:end], dtype=np.float32, copy=True)
    ramp = np.linspace(0, 1, FADE, dtype=np.float32)[:, None]
    passage[:FADE] *= ramp
    passage[-FADE:] *= ramp[::-1]
    return np.concatenate([passage, np.zeros((SILENCE_FRAMES * FRAME, 2), np.float32)])


def _validate(latent, tokens):
    if (tokens.ndim != 1 or tokens.dtype.kind not in 'iu' or not 0 < len(tokens) <= MAX_FRAMES
            or len(tokens) % 2 or tokens.min() < 0 or tokens.max() >= 32768
            or latent.shape != (len(tokens), 128) or latent.dtype != np.float32
            or not np.isfinite(latent).all()):
        raise ValueError('Style · latents ou codes musicaux invalides.')


def save_copy(path, ref):
    """Same payload as ACE's reference-style.npz. Never serialize a workflow path."""
    from .language import MUSIC_START
    tokens = np.asarray(ref['tokens'], dtype=np.int64)
    latent = ref['latent']
    _validate(latent, tokens)
    details = dict(kind='style', first=MUSIC_START, start=ref['start'], end=ref['end'])
    if ref.get('signature'):
        details['signature'] = ref['signature']
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
            tmp = Path(fp.name)
            np.savez(fp, latent=latent, tokens=tokens, details=json.dumps(details))
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def load_copy(path):
    """Resume from the song's own clip even after changing the reference or its cache."""
    from .language import MUSIC_START
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 320_000:
            raise ValueError
        with path.open('rb') as fp:
            with zipfile.ZipFile(fp) as archive:
                entries = archive.infolist()
                if (len(entries) != 3 or {i.filename for i in entries} != {'latent.npy','tokens.npy','details.npy'}
                        or any(i.compress_type != zipfile.ZIP_STORED or i.file_size > 300_000 for i in entries)):
                    raise ValueError
            fp.seek(0)
            with np.load(fp, allow_pickle=False) as data:
                latent, tokens = data['latent'], data['tokens']
                details = json.loads(data['details'].item())
        _validate(latent, tokens)
        if details['kind'] != 'style' or details['first'] != MUSIC_START:
            raise ValueError
        start, end = float(details['start']), float(details['end'])
        if not 0 <= start < end <= audio.LIMIT / audio.RATE or round((end-start)*FPS) + SILENCE_FRAMES != len(tokens):
            raise ValueError
    except (OSError, ValueError, TypeError, KeyError, EOFError, OverflowError, RuntimeError, zipfile.BadZipFile) as exc:
        raise ValueError('Style · extrait absent ou endommagé. Relance la composition.') from exc
    return dict(kind='style', start=start, end=end, latent=latent, tokens=tokens.tolist(),
                signature=details.get('signature'), tokenizer_checkpoint=None)


def prepare(path, options, root, checkpoint, progress, check, *, scope='Composer'):
    """Extract the whole mix. B's crop, strength, vocal isolation and text do not enter Style."""
    check()
    start = None if options.get('styleAuto', True) else float(options.get('styleStart', 0))
    samples = audio.read(path).T
    begin, end = window(samples, start)
    excerpt = clip(samples, begin, end).T.copy()
    del samples
    first, last = round(begin / audio.RATE, 2), round(end / audio.RATE, 2)
    progress(f'{scope} · Style 0.4.3 · extrait {first:.2f} à {last:.2f} s')
    # The audio tokenizer always uses the original BF16 model, including on INT8 jobs.
    tokenizer_checkpoint = None
    if 'int8' in checkpoint.name.lower():
        from . import model_library, provision
        checkpoint = provision.flash(root, model_library.flash(model_library.index()), 'bf16', progress)
        tokenizer_checkpoint = checkpoint
    stamp = checkpoint.stat()
    digest = hashlib.sha256(excerpt.data)
    digest.update(str(('style-0.4.3-bf16', begin, end, checkpoint.name, stamp.st_size, stamp.st_mtime_ns)).encode())
    signature = digest.hexdigest()
    cache = path.with_suffix('.style043.npz')
    if cache.is_file() and not cache.is_symlink():
        try:
            saved = load_copy(cache)
        except ValueError:
            pass
        else:
            if saved['signature'] == signature:
                progress(f"{scope} · Style · cache · {len(saved['tokens'])} codes")
                return saved

    def report(message, *args):
        return progress(message.replace('Édition', scope+' · Style', 1), *args)

    check()
    from .ms2 import encode_source
    original, leveled, paths = encode_source(excerpt, root, checkpoint, report, codes=True)
    return dict(kind='style', start=first, end=last, latent=original.numpy(), tokens=None,
                latents=leveled, paths=paths, tokenizer_checkpoint=tokenizer_checkpoint,
                cache=cache, signature=signature)


def _hidden(lm, x, check):
    """One uncached, depth-two LM forward over all reference rows with the ACE loop."""
    from .insert_lm import inject, inverse_frequencies, layer_forward, positions
    pos = positions(inverse_frequencies(lm.config, x.device), x, 0)
    layers = list(lm.layers[:16]) + list(lm.layers[8:])
    for i, layer in enumerate(layers):
        if i % 4 == 0:
            check()
        if i == 8:
            write = (x @ lm.projection.weight.T) * lm.scale
            initial = lm.initial_state.weight[:x.shape[1]].to(x.dtype)
            x = inject(initial, lm.decay, write, lm.ortho_epsilon)
        elif i == 16:
            x = inject(x, lm.decay, write, lm.ortho_epsilon)
        x = layer_forward(layer, x, pos, {})
    return x


def _tokenize(lm, tokenizer, latents, paths, progress, check, scope):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    from .influence import audio_prompt, edit_votes, listening
    from .insert_lm import rms_norm
    from .language import INSTRUCTION, MUSIC_START, VOCAB

    label = scope+' · Style · lecture musicale'
    progress(label)
    weight = lm.embed_tokens.weight
    device = weight.device
    # Match the FP32 buffers and parameters of ACE's Projector.load_state_dict
    # before the BF16 autocast on both CPU and CUDA. No RNG-consuming init.
    state = load_file(str(paths['flash-audiotok-lm-projector.safetensors']))
    p = {name: tensor.float().to(device) for name, tensor in state.items()}

    def embed(text):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        return lm.embed_tokens(torch.tensor(ids, device=device))

    body = audio_prompt(CAPTION, '')
    head = embed(f'<|im_start|>system\n# Instruction\n{INSTRUCTION}<|im_end|>\n<|im_start|>user\n{body}')
    tail = embed('<|im_end|>\n<|im_start|>assistant\n\n')

    def read(chunk):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            z = (chunk - p['mean']) / p['std']
            for i in (0, 2, 4):
                z = F.linear(z, p[f'net.{i}.weight'], p[f'net.{i}.bias'])
                if i < 4:
                    z = F.gelu(z)
            rows = z.to(torch.bfloat16)
        inputs = torch.cat([head, rows, tail, rows + p['slot'].to(rows.dtype)])[None]
        hidden = _hidden(lm, inputs, check)
        return rms_norm(lm.norm, hidden[0, -len(chunk):]).float()

    with listening(lm, paths, device, weight.dtype):
        table = weight[MUSIC_START:VOCAB].float()
        return edit_votes(latents.to(device=device, dtype=torch.float32), read, table, progress, label)


def validate_tokenizer(tokenizer):
    from .language import MUSIC_START
    for code in (0, 1, 17, 1024, 32767):
        if tokenizer.token_to_id(f'<|{code:05d}|>') != MUSIC_START + code:
            raise ValueError('Style · plage des codes musicaux incompatible avec ce checkpoint Flash.')


def listen(ref, lm, tokenizer, progress, check, *, scope='Composer'):
    """Call before user LoRAs. The audio tokenizer installs and restores its own adapter."""
    if ref['tokens'] is not None:
        return ref['tokens']
    from .insert_lm import InsertLM
    validate_tokenizer(tokenizer)
    check()
    InsertLM.prepare_reference_table(lm)
    tokens = _tokenize(lm, tokenizer, ref['latents'], ref['paths'], progress, check, scope)
    _validate(ref['latent'], np.asarray(tokens))
    ref['tokens'] = tokens
    del ref['latents'], ref['paths']
    ref['tokenizer_checkpoint'] = None
    check()
    if not ref['cache'].is_symlink():
        try:
            save_copy(ref['cache'], ref)
        except OSError:
            progress(scope+' · Style · cache indisponible')
    return tokens


def add_style(chat, ref, placement='slot'):
    """Inject the clip into the plan and music chats. The ABC chat stays untouched."""
    if placement not in PLACEMENTS:
        raise ValueError('Style · placement de référence inconnu.')
    tokens = ref['tokens']
    music = ''.join(f'<|{token:05d}|>' for token in tokens)
    if placement in ('slot', 'both'):
        empty = '\n\n# Reference\nnone\nuse_abc: '
        head, separator, tail = chat.rpartition(empty)
        if not separator:
            raise ValueError('Style · emplacement de référence absent du prompt Flash.')
        chat = head + empty.replace('none', music) + tail
    if placement in ('turn', 'both'):
        request = f'# Caption\n{CAPTION}\n\n# Lyric\n[Instrumental]\n\n\n# Reference\nnone\nuse_abc: false'
        plan = f'<think>\ncaption: {CAPTION}\nduration: {round(len(tokens) / FPS)}\n</think>'
        system, user, rest = chat.partition('<|im_start|>user\n')
        if not user:
            raise ValueError('Style · message utilisateur absent du prompt Flash.')
        chat = f'{system}{user}{request}<|im_end|>\n<|im_start|>assistant\n{plan}\n\n{music}<|im_end|>\n{user}{rest}'
    return chat
