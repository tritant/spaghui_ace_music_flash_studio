"""Read-only discovery. Workflow values never supply directories or absolute paths."""
from functools import lru_cache
import os
from pathlib import Path
from threading import RLock

from app_paths import PROJECT_ROOT

_LOCAL = PROJECT_ROOT / 'models'
_LOCK = RLock()
_snapshot = None
_files = {}


def _libraries():
    from model_paths import read_settings
    settings = read_settings()
    paths = [_LOCAL, *(Path(p) for p in settings['folders'].values() if p)]
    if settings['root']:
        paths.append(Path(settings['root']))
    return tuple(dict.fromkeys(paths))


def _flash_name(name):
    return name.endswith('.safetensors') and 'ace' in name and 'flash' in name


def _scan(paths):
    results = {}
    visited = set()
    for path in paths:
        try:
            root = path.resolve()
        except (OSError, RuntimeError):
            continue
        for directory, dirs, names in os.walk(root, followlinks=False):
            folder = Path(directory)
            if folder in visited:
                dirs.clear()
                continue
            visited.add(folder)
            dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d != '__pycache__'
                             and not (folder/d).is_symlink()
                             and not getattr(folder/d, 'is_junction', lambda: False)())
            for name in sorted(names):
                key = name.casefold()
                # Do not stat or resolve thousands of unrelated shared files.
                if (key in {'model.safetensors','hdemucs_high_trained.pt','ace_spec_encoder_v2.safetensors',
                            'hissyfilter.safetensors','ms2_latent_encoder.safetensors'}
                        or key.startswith('flash-audiotok-') or key.endswith('.gguf') or _flash_name(key)):
                    results.setdefault(key, []).append((folder/name, root))
    return results


def index(refresh=False):
    # The studio polls /list every 2.6 s. Only rebuild on changed settings,
    # explicit refresh or a cache miss before provisioning.
    global _snapshot, _files
    paths = _libraries()
    with _LOCK:
        if refresh or paths != _snapshot:
            _files = _scan(paths)
            _snapshot = paths
        return _files


def candidates(name, files=None, size=None):
    if files is None:
        files = index()
    for path, root in files.get(name.casefold(), ()):
        try:
            length = path.stat().st_size
            if size is not None and length != size:
                continue
            if length and path.is_file() and path.resolve().is_relative_to(root):
                yield path
        except (OSError, RuntimeError):
            continue


@lru_cache(maxsize=1)
def _schema():
    # Build only shapes on the meta device, once. Keep this in sync with
    # Engine.hydrate without listing thousands of model-specific names.
    from .engine import (torch, nn, OPS, FlashLM, Qwen35Config, Qwen35Transformer,
                         AceMusicFlashDiT, AceMusicFlashDecoder)
    shapes = {}
    def add(prefix, module):
        shapes.update((prefix + k, tuple(v.shape)) for k,v in module.state_dict().items() if v.is_meta)
    with torch.device('meta'):
        dtype = torch.bfloat16
        add('text_encoders.lm.', FlashLM(dtype,'meta',OPS))
        tower = Qwen35Transformer(Qwen35Config(hidden_size=1024,intermediate_size=3584),'meta',dtype,OPS)
        for name in ('prompt_encoder','lyrics_encoder'):
            add('text_encoders.'+name+'.', tower)
        add('model.diffusion_model.', AceMusicFlashDiT('meta',dtype,OPS))
        add('vae.', AceMusicFlashDecoder(nn))
    return shapes


def _matches_flash(checkpoint):
    keys = set(checkpoint.keys())
    meta = checkpoint.metadata() or {}
    for kind in ('lm','dit'):
        name = 'ace_'+kind+'_tokenizer_json'
        if name in meta:
            if not meta[name].strip():
                return False
        elif 'text_encoders.'+name not in keys:
            return False
        else:
            tok = checkpoint.get_slice('text_encoders.'+name)
            if tok.get_dtype()!='U8' or not all(tok.get_shape()):
                return False
    if not all(any(k.startswith(prefix) for k in keys) for prefix in
               ('text_encoders.lm.', 'text_encoders.prompt_encoder.', 'text_encoders.lyrics_encoder.',
                'model.diffusion_model.', 'vae.')):
        return False
    for name, shape in _schema().items():
        if name not in keys:
            return False
        tensor = checkpoint.get_slice(name)
        if tuple(tensor.get_shape()) != shape:
            return False
        if name.endswith('.weight') and name[:-7]+'.comfy_quant' in keys:
            scale = name+'_scale'
            if tensor.get_dtype()!='I8' or scale not in keys or not shape:
                return False
            rows = checkpoint.get_slice(scale)
            if rows.get_dtype()!='F32' or rows.get_shape() not in ([shape[0]], [shape[0],1]):
                return False
        elif tensor.get_dtype() not in ('F16','BF16','F32','F64'):
            return False
    return True


@lru_cache(maxsize=256)
def _checkpoint(path, stamp):
    # Avoid loading LoRAs or a standalone encoder as a complete Flash model.
    # Inspect the safetensors header only, never read gigabytes during listing.
    try:
        from safetensors import safe_open, SafetensorError
    except ImportError:
        return False
    try:
        # Validate offsets against the file size without loading any tensor.
        with safe_open(str(path),framework='pt',device='cpu') as checkpoint:
            return _matches_flash(checkpoint)
    except (SafetensorError,ValueError,OSError,RuntimeError):
        return False


def flash(files):
    # Preserve the old priority and filename keys of saved workflows.
    result = {}
    def register(path):
        if path.name in result:
            return
        try:
            st = path.stat()
            if _checkpoint(path, (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)):
                result[path.name] = path
        except OSError:
            pass

    direct = (_LOCAL/'ace_music', _LOCAL/'checkpoints')
    for folder in direct:
        for path in sorted(folder.glob('*.safetensors')):
            if _flash_name(path.name.casefold()) and path.is_file():
                register(path)
    for name in files:
        if not _flash_name(name):
            continue
        for path in candidates(name, files):
            register(path)
    return result
