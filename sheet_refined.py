"""On-demand assets for the three optional Cover / Partition transcribers."""
import json
from pathlib import Path
import shutil
import uuid

from . import provision as assets


NAMES = {
    'refined': 'SheetSage2 Refined',
    'refined_beats': 'Refined + HeadBeats',
    'refined_beats_melody': 'Refined + HeadBeats + HeadMelody',
}
SPEC = json.loads(Path(__file__).with_suffix('.json').read_text('utf8'))
BASE = assets.SHEET[0]
ENCODER = 'sheetsage2/model.safetensors'
NOTATION = {
    '__init__.py', 'chord_spelling_sheetsage2.py', 'exports_sheetsage2.py',
    'generation_sheetsage2.py', 'io_sheetsage2.py', 'midi_sheetsage2.py',
    'notation_sheetsage2.py', 'LICENSE', 'THIRD_PARTY_NOTICES.md',
}


def identity(choice):
    if not isinstance(choice, str) or choice not in NAMES:
        raise ValueError('Moteur de transcription ABC inconnu.')
    return dict(engine=choice, weights=SPEC['revision'], code=SPEC['code_revision'],
                notation=BASE['revision'], adapter=1)


def _install_file(url, spec, path, progress, source=None):
    if assets.checked(path, spec, progress):
        return path
    if source and not path.exists() and assets.checked(source, spec, progress):
        # Reuse the installed notation writer without importing the other LM.
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name('.'+uuid.uuid4().hex+'.part')
        try:
            shutil.copyfile(source, tmp)
            if not assets.valid(tmp, spec, progress):
                raise ValueError('Copie du module ABC invalide.')
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return path
    return assets.fetch(dict(spec, url=url), path, progress)


def _packages(root, folder, progress):
    code = folder/'modules'/SPEC['code_revision'][:12]
    for name, spec in SPEC['code'].items():
        url = f"https://raw.githubusercontent.com/anime-song/SheetSage2-Refined/{SPEC['code_revision']}/{name}"
        _install_file(url, spec, code/name, progress)
    for spec in BASE['files']:
        name = spec['path']
        if name in NOTATION:
            url = f"https://huggingface.co/{BASE['repository']}/resolve/{BASE['revision']}/{name}"
            _install_file(url, spec, code/'ss2'/name, progress, root/BASE['directory']/name)
    return code


def _weights(folder, choice, progress):
    # A model in another configured library is read-only. Missing heads always
    # go in the node's own cache. Never trust a filename or file length alone.
    dest = folder/'weights'/SPEC['revision'][:12]
    sources = None
    files = {}
    for name, spec in sorted(SPEC['weights'].items(), key=lambda pair: pair[1]['size']):
        if name == 'heads/beat-v7u.safetensors' and choice == 'refined':
            continue
        if name == 'heads/melody-m4.safetensors' and choice != 'refined_beats_melody':
            continue
        if assets.checked(dest/name, spec, progress):
            files[name] = dest/name
            continue
        if sources is None:
            shared = assets.library.index(refresh=True)
            matches = assets.library.candidates('model.safetensors', shared, SPEC['weights'][ENCODER]['size'])
            sources = [p.parent.parent for p in matches
                       if p.parent.name == 'sheetsage2' and p.parent.parent != dest]
        for source in sources:
            if assets.checked(source/name, spec, progress):
                files[name] = source/name
                break
        else:
            url = f"https://huggingface.co/anime-song/SheetSage2-Refined/resolve/{SPEC['revision']}/{name}"
            files[name] = assets.fetch(dict(spec, url=url), dest/name, progress)
    return files


def _runtime(root, folder, progress):
    # Reuse the original private environment read-only if already installed.
    # A fresh Refined install does not require the original 2.7 GB weights.
    if assets._sheet_installed(root/'sheetsage2'):
        return assets.interpreter(root/'sheetsage2')
    if assets._sheet_installed(folder):
        return assets.interpreter(folder)
    exe, py = assets.python_env(root, folder, progress)
    install = [exe, 'pip', 'install', '--python', py]
    import torch
    wheel = 'cu128' if torch.cuda.is_available() else 'cpu'
    index = ['--index-url', 'https://download.pytorch.org/whl/'+wheel] if assets.system() != 'mac' else []
    assets.run([*install, 'torch==2.8.0', 'torchaudio==2.8.0', *index],
               root, progress, 'Refined · PyTorch privé '+wheel)
    assets.run([*install, 'numpy==1.24.3', 'scipy==1.13.1', 'pretty_midi==0.2.10',
                'mido==1.3.3', 'mir_eval==0.8.2', 'setuptools==78.1.1',
                'safetensors==0.5.3', 'soundfile==0.13.1'],
               root, progress, 'Refined · dépendances privées')
    (folder/'ready').touch()
    return py


def prepare(root, choice, progress):
    identity(choice)
    folder = root/'sheetsage2_refined'
    with assets.locked(root, progress):
        progress(NAMES[choice]+' · vérification des fichiers')
        folder.mkdir(parents=True, exist_ok=True)
        code = _packages(root, folder, progress)
        py = _runtime(root, folder, progress)
        # Install the beat tracker's dependencies outside either environment.
        extra = folder/'numba-0.61.2'
        if choice != 'refined' and not (extra/'ready').is_file():
            assets.run([assets.uv(root, progress), 'pip', 'install', '--python', py,
                        '--target', extra, '--no-deps', 'numba==0.61.2', 'llvmlite==0.44.0'],
                       root, progress, 'HeadBeats · dépendances privées')
            (extra/'ready').touch()
        weights = _weights(folder, choice, progress)
    return dict(sheetModel=choice, python=py, modules=code, extra=extra, weights=weights)


def arguments(dirs, tmp):
    # Resolve verified files for this run only. The downloaded config and
    # external model directories stay unchanged, even for partial installs.
    files = dirs['weights']
    def resolve(value):
        if isinstance(value, dict):
            return {k: resolve(v) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(v) for v in value]
        if isinstance(value, str) and value in files:
            return str(files[value].resolve())
        return value
    config = json.loads(files['config.json'].read_text('utf8'))
    (tmp/'config.json').write_text(json.dumps(resolve(config)), 'utf8')
    args = ['--engine', dirs['sheetModel'], '--modules', str(dirs['modules'])]
    if dirs['sheetModel'] != 'refined':
        args += ['--extra', str(dirs['extra'])]
    return args
