"""Install only the assets required by the active studio job. No work on import."""
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.error import HTTPError, URLError
import zipfile
from threading import RLock
from . import model_library as library

HERE = Path(__file__).resolve().parent
CATALOG = json.loads((HERE / 'resources.json').read_text('utf8'))
SHEET = json.loads((HERE / 'sheetsage2.json').read_text('utf8'))
HD = 'hdemucs_high_trained.pt'
FLASH = {
    'int8': dict(
        url='https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/resolve/main/checkpoints/ace_music_v1_flash_int8_convrot.safetensors',
        size=6916029163, sha256='488199ccb20e60b094a89b4f0a1e3a1d490a474e82eafe81ccb7c8baaa7fa71f'),
    'bf16': dict(
        url='https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/resolve/bac6d539d2adf88d6659a4649b078525dc561bb6/ace_music_v1_flash_bf16.safetensors',
        size=10645170395, sha256='07fb85b6fd122c5de4b8f897548b9d2ecef677ae83eb0d4e3d3b4a33406995dd')
}
DEFAULTS = dict(sep='htdemucs-6s', asr='qwen3-asr-small', midi='dettato', svc='soulx-svc', svs='soulx-svs')


def retired_separator(name):
    """IDs used by old workflows and by local copies of the retired recipes."""
    pattern = r'deformer(?:[-_][ms])?(?:[-_](?:f32|f16|bf16))?'
    return isinstance(name, str) and re.fullmatch(pattern, name.strip(), re.I) is not None


def filename(entry):
    return entry['url'].rsplit('/', 1)[1]


def token():
    # The host may have set its session token after startup. Do not copy it to disk.
    for name in ('spaghui_app.server', 'server', '__main__'):
        manager = getattr(sys.modules.get(name), 'MODEL_DOWNLOADS', None)
        value = getattr(manager, 'token', None)
        if isinstance(value, str) and value:
            return value
    if os.environ.get('HF_TOKEN'):
        return os.environ['HF_TOKEN']
    try:
        from huggingface_hub import get_token
        return get_token() or ''
    except (ImportError, OSError):
        return ''


def system():
    arch = platform.machine().lower()
    if sys.platform == 'darwin' and arch == 'arm64':
        return 'mac'
    if arch in ('amd64', 'x86_64') and sys.platform in ('win32', 'linux'):
        return 'windows' if os.name == 'nt' else 'linux'
    raise RuntimeError('Aucun moteur automatique disponible pour cette plateforme.')


def valid(path, spec, progress):
    if not path.is_file() or path.stat().st_size != spec.get('size', path.stat().st_size):
        return False
    if not ('sha256' in spec or 'git_oid' in spec):
        return bool(path.stat().st_size)
    digest = (hashlib.sha256() if 'sha256' in spec else
              hashlib.sha1(f"blob {spec['size']}\0".encode()))
    with path.open('rb') as f:
        while chunk := f.read(8 << 20):
            progress('')
            digest.update(chunk)
    return digest.hexdigest() == spec.get('sha256', spec.get('git_oid'))


_verified = {}
_verify_lock = RLock()


def checked(path, spec, progress):
    """Check known external resources once per file revision, never in the UI poll."""
    try:
        st = path.stat()
        if 'size' in spec and st.st_size != spec['size']:
            return False
        key = (path, spec.get('sha256'), spec.get('git_oid'))
        stamp = (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_dev, st.st_ino)
        with _verify_lock:
            if _verified.get(key) == stamp:
                return True
        if not valid(path, spec, progress):
            return False
        with _verify_lock:
            if len(_verified) >= 512:
                _verified.clear()
            _verified[key] = stamp
        return True
    except OSError:
        return False


def weights(folder, specs, progress):
    """Reuse individually verified assets even when they live in different folders."""
    found = {}
    for refresh in (False, True):
        files = library.index(refresh=refresh)
        for name, spec in specs.items():
            if name in found:
                continue
            local = folder/name
            if checked(local, spec, progress):
                found[name] = local
                continue
            for path in library.candidates(name, files):
                if path != local and checked(path, spec, progress):
                    progress('Modèle existant · '+path.name)
                    found[name] = path
                    break
        if len(found)==len(specs):
            break
    for name, spec in specs.items():
        if name not in found:
            found[name] = fetch(spec, folder/name, progress)
    return found


def fetch(spec, path, progress, *, validate=None):
    """Only bundled manifests supply URLs. Resume validated ranges and publish atomically."""
    from spaghui_app.model_manager import open_download
    url = spec['url']
    size = spec.get('size')
    if path.exists():
        if not valid(path, spec, progress):
            raise ValueError(f'Fichier local incompatible, conservé sans modification : {path}')
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.partial')
    marker = path.with_name(path.name + '.etag')
    hf = url.startswith('https://huggingface.co/')
    auth = token() if hf else ''
    offset = part.stat().st_size if part.is_file() else 0
    tag = marker.read_text('utf8') if marker.is_file() else ''
    label = 'Téléchargement · ' + path.name
    progress(label)
    try:
        if not size or offset != size:
            if not tag or (size and offset > size):
                offset = 0
            if size and shutil.disk_usage(path.parent).free < size - offset:
                raise ValueError('Espace disque insuffisant pour '+path.name)
            with open_download(url, auth, offset=offset, validator=tag) as reply:
                if reply.status == 206:
                    if not offset or not reply.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                        raise ValueError('Plage de téléchargement invalide.')
                elif reply.status == 200:
                    offset = 0
                else:
                    raise ValueError('Réponse de téléchargement inattendue.')
                total = size or (int(reply.headers.get('Content-Length') or 0) + offset)
                with part.open('ab' if offset else 'wb') as f:
                    marker.write_text(reply.headers.get('ETag') or reply.headers.get('Last-Modified') or '', 'utf8')
                    seen = -1
                    while chunk := reply.read(4 << 20):
                        offset += len(chunk)
                        if offset > (size or (1 << 30)):
                            raise ValueError('Fichier plus volumineux que prévu.')
                        f.write(chunk)
                        pct = int(100 * offset / total) if total else 0
                        if total and pct // 5 != seen:
                            seen = pct // 5
                            progress(f'{label} · {pct}%')
                        else:
                            progress('')
                if total and offset != total:
                    raise RuntimeError('Téléchargement incomplet. Relance le même rendu pour reprendre.')
        progress('Vérification · '+path.name)
        if not valid(part, spec, progress):
            part.unlink(missing_ok=True)
            raise ValueError('Intégrité incorrecte : '+path.name)
        if validate:
            try:
                validate(part)
            except Exception:
                part.unlink(missing_ok=True)
                raise
        if path.exists():
            raise FileExistsError(path)
        part.rename(path)
        marker.unlink(missing_ok=True)
        return path
    except HTTPError as exc:
        if hf and exc.code in (401, 403):
            repo = url.split('/resolve/')[0]
            raise ValueError(f'Accès refusé par Hugging Face pour {repo}. Vérifie les conditions du modèle et le jeton du Model Manager, puis relance.') from None
        raise RuntimeError(f'{path.name} · HTTP {exc.code}. Relance le rendu pour réessayer.') from None
    except (URLError, TimeoutError, ConnectionError):
        raise RuntimeError(f'{path.name} · connexion interrompue. Relance pour reprendre.') from None


@contextmanager
def locked(root, progress):
    from filelock import FileLock, Timeout
    root.mkdir(exist_ok=True, parents=True)
    lock = FileLock(str(root / '.ace-install.lock'))
    while True:
        try:
            lock.acquire(timeout=.4)
            break
        except Timeout:
            progress('')
    try:
        yield
    finally:
        lock.release()


def flash(root, installed, choice, progress):
    def lookup(options):
        if choice in options:
            return options[choice]
        if choice in ('', 'auto', None) and options:
            return options[min(options, key=lambda n: ('int8' not in n.lower(), n))]
        for key, spec in FLASH.items():
            name = filename(spec)
            if choice in (key, name):
                return next((p for n,p in options.items() if n.casefold()==name.casefold()),None)

    found = lookup(installed)
    if found:
        return found
    with locked(root, progress):
        found = lookup(library.flash(library.index(refresh=True)))
        if found:
            return found
        selected = 'int8' if choice in ('', 'auto', None) else choice
        for key, spec in FLASH.items():
            name = filename(spec)
            if selected in (key, name):
                return fetch(spec, root / name, progress)
    raise ValueError('Le checkpoint sélectionné est introuvable. Choisis Auto, INT8 ou BF16.')


def demucs(root, progress):
    path = root / HD
    if path.is_file():
        return path
    for refresh in (False, True):
        for other in library.candidates(HD, library.index(refresh=refresh)):
            # audio.demucs loads weights_only and validates the full state dict.
            progress('Modèle existant · '+other.name)
            return other
    def validate(part):
        import torch
        from .hdemucs import hdemucs_high
        model = hdemucs_high(['drums','bass','other','vocals'])
        model.load_state_dict(torch.load(str(part), map_location='cpu', weights_only=True))
    with locked(root, progress):
        return fetch(dict(url='https://download.pytorch.org/torchaudio/models/'+HD), path,
                     progress, validate=validate)


def private_env(root):
    env = {k:v for k,v in os.environ.items() if not k.startswith(('UV_', 'PIP_', 'PYTHON', 'HF_TOKEN'))
           and k not in ('VIRTUAL_ENV', 'CONDA_PREFIX', 'HUGGING_FACE_HUB_TOKEN')}
    env.update(UV_PYTHON_INSTALL_DIR=str(root/'.runtime'/'python'),
               UV_CACHE_DIR=str(root/'.runtime'/'cache'),
               UV_NO_PROGRESS='1', UV_NO_CONFIG='1', PYTHONNOUSERSITE='1', PYTHONUTF8='1')
    return env


def run(cmd, root, progress, label):
    progress(label)
    with subprocess.Popen([str(x) for x in cmd], stdin=subprocess.DEVNULL, cwd=root,
                          env=private_env(root), creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
        try:
            while proc.poll() is None:
                progress('')
                try:
                    proc.wait(.4)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                proc.kill()
    if proc.returncode:
        raise RuntimeError(f'{label} · échec de la préparation privée. Voir la console SpaghUI.')


def uv(root, progress):
    spec = CATALOG['uv'][system()]
    path = root / '.runtime' / spec['sha256'][:12] / ('uv.exe' if os.name=='nt' else 'uv')
    if path.is_file():
        return path
    archive = fetch(spec, path.parent / filename(spec), progress)
    target = path.with_suffix('.tmp')
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            member = next(m for m in z.namelist() if Path(m).name == path.name)
            with z.open(member) as f, target.open('wb') as out:
                shutil.copyfileobj(f, out)
    else:
        with tarfile.open(archive, 'r:gz') as z:
            member = next(m for m in z if m.isfile() and Path(m.name).name == path.name)
            with z.extractfile(member) as f, target.open('wb') as out:
                shutil.copyfileobj(f, out)
    target.chmod(0o755)
    target.replace(path)
    return path


def interpreter(folder):
    return folder / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def python_env(root, folder, progress):
    exe = uv(root, progress)
    py = interpreter(folder)
    if not py.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        run([exe, 'venv', '--python', '3.11', folder/'.venv'], root, progress,
            'Préparation de Python 3.11 privé')
    return exe, py


def _sheet_installed(folder):
    return interpreter(folder).is_file() and (folder/'ready').is_file()


def _complete(folder, item):
    try:
        return all((folder/e['path']).is_file() and (folder/e['path']).stat().st_size == e['size']
                   for e in item['files'])
    except OSError:
        return False


def _bundle(root, item, files, progress=None):
    local = root/item['directory']
    if _complete(local, item):
        return local
    # Both repositories use model.safetensors, so the filename alone is insufficient.
    size = next(e['size'] for e in item['files'] if e['path']=='model.safetensors')
    for path in library.candidates('model.safetensors', files, size):
        folder = path.parent
        if folder == local or not _complete(folder, item):
            continue
        if progress is None:
            return folder
        # The runner uses trust_remote_code. Check the pinned code, configs and
        # weights before ever supplying a repository to pip or Transformers.
        entries = sorted(item['files'], key=lambda e:e['size'])
        if all(checked(folder/e['path'], e, progress) for e in entries):
            return folder
    return None


def sheet_ready(root, files):
    return _sheet_installed(root/'sheetsage2') and all(_bundle(root,item,files) for item in SHEET)


def sheet_args(dirs):
    return ['--model-dir', str(dirs['SheetSage2']), '--encoder-dir', str(dirs['MERT-v2-FullSong'])]


def sheet(root, progress):
    folder = root / 'sheetsage2'
    with locked(root, progress):
        dirs = {}
        for refresh in (False, True):
            files = library.index(refresh=refresh)
            for item in SHEET:
                name = Path(item['directory']).name
                if name in dirs:
                    continue
                found = _bundle(root, item, files, progress)
                if found:
                    dirs[name] = found
                    if found != root/item['directory']:
                        progress('Modèle existant · '+name)
            if len(dirs) == len(SHEET):
                break
        pending = []
        for item in SHEET:
            name = Path(item['directory']).name
            if name not in dirs:
                dirs[name] = root/item['directory']
                pending.extend((item,e) for e in item['files'])
        # Keep the original gated-repository access checks ahead of large downloads.
        for item,entry in sorted(pending, key=lambda x:(x[1]['path']!='config.json',x[1]['size'])):
            url = f"https://huggingface.co/{item['repository']}/resolve/{item['revision']}/{entry['path']}"
            fetch(dict(entry,url=url),root/item['directory']/entry['path'],progress)
        if _sheet_installed(folder):
            return dirs
        folder.mkdir(parents=True, exist_ok=True)
        exe,py = python_env(root, folder, progress)
        install = [exe,'pip','install','--python',py]
        import torch
        wheel = 'cu128' if torch.cuda.is_available() else 'cpu'
        torch_index = ['--index-url','https://download.pytorch.org/whl/'+wheel] if system()!='mac' else []
        run([*install,'torch==2.8.0','torchaudio==2.8.0',*torch_index],
            root,progress,'SheetSage2 · PyTorch privé '+wheel)
        run([*install,'-r',dirs['SheetSage2']/'requirements.txt','soundfile'],
            root,progress,'SheetSage2 · dépendances privées')
        result = folder/'check.json'
        result.unlink(missing_ok=True)
        run([py,'-I','-B',HERE/'sheetsage2_runner.py','--root',folder,*sheet_args(dirs),'--check','--result',result],
            root,progress,'Vérification de SheetSage2')
        state = json.loads(result.read_text('utf8'))
        if not state.get('ok'):
            raise RuntimeError(state.get('error') or 'Environnement SheetSage2 incomplet.')
        (folder/'ready').touch()
        return dirs


def cpp_engine(root, spec, progress):
    custom = os.environ.get('ACEMUSIC_AUDIOCPP_SERVER')
    if custom and Path(custom).is_absolute() and Path(custom).is_file():
        return Path(custom)
    machine = system()
    item = CATALOG['engines'][machine]
    folder = root/'.runtime'/'audio.cpp'/item['raw'][:12]
    binary = folder/('audiocpp_server.exe' if os.name == 'nt' else 'audiocpp_server')
    if not binary.exists():
        archive = fetch(item, folder/filename(item), progress)
        part = binary.with_suffix('.tmp')
        with gzip.open(archive, 'rb') as src, part.open('wb') as out:
            shutil.copyfileobj(src, out)
        if not valid(part, dict(sha256=item['raw']), progress):
            part.unlink()
            raise ValueError('Moteur audio.cpp invalide.')
        part.chmod(0o755)
        part.replace(binary)
    if spec:
        fetch(spec, folder/'model_specs'/filename(spec), progress)
    return binary


def local_tool(root, name, kinds):
    from .audiocpp import recipe
    config = recipe(root, name, kinds)
    align = None
    if config.get('aligner'):
        folder = root/'audio.cpp'
        align = (folder/config['aligner']).resolve(strict=True)
        if not align.is_relative_to(folder.resolve()):
            raise ValueError('Aligneur hors du dossier audio.cpp.')
        if not align.is_file():
            raise ValueError('Aligneur audio.cpp invalide.')
    return config, align


def tool(root, kind, requested, progress, *, defer_engine=False):
    from .audiocpp import recipe
    name = requested or DEFAULTS.get(kind, '')
    if not isinstance(name, str) or not re.fullmatch('[a-zA-Z0-9_-]{1,64}', name):
        raise ValueError('Modèle de piste inconnu.')
    folder = root/'audio.cpp'
    target = folder/(name+'.json')
    item = CATALOG['tools'].get(name)
    if not target.is_file() and (not item or item['recipe']['kind'] != kind):
        raise ValueError('Ce modèle de piste est introuvable.')
    with locked(root, progress):
        config = saved = None
        if target.is_file():
            try:
                config, align = local_tool(root, name, {kind})
            except FileNotFoundError:
                # A catalog recipe may outlive its GGUF or aligner. Only
                # recover known filenames. Preserve hand-edited recipes.
                if not item or item['recipe']['kind'] != kind:
                    raise
                saved = json.loads(target.read_text('utf8'))
                expected = filename(item['aligner']) if 'aligner' in item else None
                if saved.get('path') != filename(item) or saved.get('aligner') != expected:
                    raise
        if config is None:
            specs = {filename(item): item}
            if 'aligner' in item:
                specs[filename(item['aligner'])] = item['aligner']
            paths = weights(folder, specs, progress)
            conf = dict(item['recipe'], backend='metal' if system()=='mac' else 'cpu', path=filename(item))
            if 'aligner' in item:
                conf['aligner'] = filename(item['aligner'])
            if saved is not None:
                conf = saved
            elif all(p.parent==folder for p in paths.values()):
                tmp = target.with_suffix('.tmp')
                tmp.write_text(json.dumps(conf,ensure_ascii=False), 'utf8')
                tmp.replace(target)
            # Do not persist absolute paths or load recipes from a shared library.
            conf['path'] = str(paths[conf['path']])
            config = recipe(root, name, {kind}, config=conf)
            align = paths.get(config.get('aligner'))
        if align:
            config.setdefault('session_options',{})['qwen3_asr.forced_aligner_path'] = str(align)
        binary = None if defer_engine else cpp_engine(root, item.get('spec') if item else None, progress)
    return config, binary


def helper(root, kind, progress):
    """Optional codec or score conversion package in a pack-owned environment."""
    dep = {'ffmpeg':'imageio-ffmpeg==0.6.0', 'xml':'music21==9.7.1'}[kind]
    folder = root/'.runtime'/'exports'
    py = interpreter(folder)
    ready = folder/(kind+'.ready')
    with locked(root, progress):
        if not ready.exists() or not py.is_file():
            exe,py = python_env(root, folder, progress)
            run([exe,'pip','install','--python',py,dep],root,progress,'Préparation de '+dep)
            ready.touch()
    return py


def ffmpeg(root, progress):
    present = shutil.which('ffmpeg')
    if present:
        return present
    py = helper(root, 'ffmpeg', progress)
    data = subprocess.check_output([str(py),'-I','-c',
        'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())'],
        env=private_env(root),timeout=30)
    return os.fsdecode(data.strip())
