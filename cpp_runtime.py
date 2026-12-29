"""Shared private Vulkan runtime for Dettato and the catalog separators."""
from http.client import HTTPException
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import time
import re
import subprocess
import tarfile
import tempfile
import zipfile

from . import audiocpp, provision


def managed_platform():
    custom = os.environ.get('ACEMUSIC_AUDIOCPP_SERVER')
    if custom and Path(custom).is_absolute() and Path(custom).is_file():
        return None
    return provision.system()


def _unpack(archive, target, progress):
    # Only the server, its sibling libraries and the Dettato spec are needed.
    def copy(name, source):
        name = name.replace('\\', '/').removeprefix('./')
        if not (name == 'model_specs/dettato.json' or
                re.fullmatch(r'audiocpp_server(?:\.exe)?|[\w.-]+\.dll|libggml[\w.-]*\.so(?:\.\d+)*', name)):
            return
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with source() as src, path.open('xb') as dst:
            while chunk := src.read(4 << 20):
                progress('')
                dst.write(chunk)
        if name == 'audiocpp_server':
            path.chmod(0o755)

    if archive.suffix == '.zip':
        with zipfile.ZipFile(archive) as files:
            for info in files.infolist():
                copy(info.filename, lambda: files.open(info))
    else:
        with tarfile.open(archive, 'r|gz') as files:
            for info in files:
                if info.isfile():
                    copy(info.name, lambda: files.extractfile(info))


def portable(root, platform, progress, label='Dettato'):
    spec = provision.CATALOG['dettato_engines'][platform]
    folder = root/'.runtime'/'audio.cpp'/('dettato-'+spec['sha256'][:16])
    name = 'audiocpp_server.exe' if platform == 'windows' else 'audiocpp_server'
    with provision.locked(root, progress):
        if not folder.exists():
            folder.parent.mkdir(parents=True, exist_ok=True)
            archive = provision.fetch(spec, folder.parent/provision.filename(spec), progress)
            progress(f'{label} · Installation du moteur Vulkan')
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                stage = Path(tmp)/'runtime'
                _unpack(archive, stage, progress)
                if not (stage/name).is_file() or not (stage/'model_specs'/'dettato.json').is_file():
                    raise ValueError('Moteur audio.cpp incomplet.')
                stage.rename(folder)
            try:
                archive.unlink()
            except OSError:
                pass
    return folder/name


def gpu(binary):
    # Use the runtime's device index, which need not match PyTorch's CUDA index.
    reply = subprocess.run([str(binary), '--list-devices', '--json'], cwd=binary.parent,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
                           timeout=12, creationflags=audiocpp.NO_WINDOW)
    devices = json.loads(reply.stdout)['devices']
    choices = [d for d in devices if d.get('backend') == 'vulkan' and
               d.get('type') in ('gpu', 'igpu') and type(d.get('index')) is int and d['index'] >= 0 and
               not re.search('llvmpipe|lavapipe|swiftshader|software rasterizer',
                             f"{d.get('description')} {d.get('name')}", re.I)]
    return max(choices, key=lambda d: (d['type'] == 'gpu',
               (d.get('memory') or {}).get('free_bytes') or 0), default=None)


class SplitMonitor:
    """Collect per-request events on the job thread, never checkpoint on a worker."""

    def __init__(self, label, progress, trace, family, samples):
        self.label, self.report, self.trace = label, progress, trace
        self.events = SimpleQueue()
        self.start = self.last = time.monotonic()
        self.phase = 'Chargement'
        self.previous = None
        self.done = self.offset = self.frames = self.step = self.total = 0
        self.family = family.encode('ascii')
        if family == 'dbs':
            # Catalog DBS-BSRNN, 3 s windows, 1.5 s hop at 44.1 kHz.
            frames = (samples * 147 + 159) // 160
            self.total = 1 + (max(0, frames-132300) + 66149) // 66150

    def chunks(self, done, total, stage, unit):
        # Optional /v1/tasks/progress support in the CPU/Metal engine.
        if type(done) is int and type(total) is int and 0 <= done <= total:
            self.events.put(('Calcul', done, total))

    def _trace(self):
        # The portable v0.9.9 engine has no progress endpoint. Its RoFormer
        # and DBS timing traces contain one ISTFT marker per completed window.
        if self.trace is None:
            return
        try:
            with self.trace.open('rb') as src:
                src.seek(self.offset)
                buf = src.read(256 * 1024)
        except OSError:
            return
        lines = buf[:buf.rfind(b'\n')+1]
        self.offset += len(lines)
        before = self.done
        for line in lines.splitlines():
            if not line.startswith((b'[TRACE ', b'[TIMING ')):
                continue
            fields = line.partition(b'] ')[2].split()
            if len(fields) != 2:
                continue
            key, value = fields
            if key == self.family + b'.istft_ms':
                self.done += 1
            elif len(value) <= 16 and value.isdigit():
                if key == self.family + b'.session.frames':
                    self.frames = int(value)
                elif key == self.family + b'.session.step':
                    self.step = int(value)
        if self.frames and self.step:
            self.total = (self.frames + self.step - 1) // self.step
        if self.done > before and self.total:
            self.emit('Calcul', self.done, max(self.done, self.total))

    def emit(self, phase, done, total):
        event = (phase, done, total)
        if event == self.previous:
            return
        self.previous = event
        self.phase = phase
        self.report(self.label + ' · ' + phase, done, total)
        self.last = time.monotonic()

    def __call__(self):
        while True:
            try:
                phase, done, total = self.events.get_nowait()
            except Empty:
                break
            if phase == 'Calcul' and self.phase not in ('Calcul','Chargement'):
                continue
            if self.phase == 'Calcul' and phase != 'Calcul':
                self._trace()
            self.emit(phase, done, total)
        if self.phase == 'Calcul':
            self._trace()
        now = time.monotonic()
        if now-self.last >= 20:
            self.report(f'{self.label} · {self.phase} · {now-self.start:.0f} s écoulées')
            self.last = now


def _split_attempt(config, binary, audio, folder, started):
    # Only failures inside the worker qualify for retry. Cancellation on the
    # job thread must propagate directly, even if it is a RuntimeError.
    try:
        return audiocpp.separate(config, binary, audio, folder, started), None
    except (OSError, RuntimeError, ValueError, KeyError, HTTPException) as exc:
        return None, exc


def separate(root, name, audio, progress, call):
    config, _ = provision.tool(root, 'sep', name, progress, defer_engine=True)
    item = provision.CATALOG['tools'].get(name, {})
    spec = item.get('spec')
    label = 'Séparation · ' + name
    # Old catalog installations have a generated CPU recipe. Upgrade it in
    # memory only, preserving custom executables, other models and backends.
    managed = (spec and item['recipe']['kind'] == 'sep' and
               config['family'] == item['recipe']['family'] and
               Path(config['path']).name == provision.filename(item) and
               config['backend'] == 'cpu' and
               os.environ.get('ACE_SEPARATOR_DEVICE', 'auto').lower() != 'cpu')
    platform = managed_platform() if managed else None
    attempts = []
    if platform in provision.CATALOG['dettato_engines']:
        progress(label + ' · Détection GPU')
        # A checkpoint can raise the same exception class as a download.
        # Never turn an interruption into a CPU retry.
        interrupted = False
        def report(message):
            nonlocal interrupted
            try:
                progress(message)
            except Exception:
                interrupted = True
                raise

        try:
            binary = portable(root, platform, report, 'Séparation')
            device = gpu(binary)
            if device:
                # The original Dettato installation retains only its own spec.
                # Install the selected family's verified spec beside the server.
                with provision.locked(root, report):
                    provision.fetch(spec, binary.parent/'model_specs'/provision.filename(spec), report)
                description = device.get('description') or device.get('name') or device['index']
                attempts.append((binary, dict(config, backend='vulkan', _gpu_device=device['index']),
                                 f'Vulkan · {description}'))
            else:
                report(label + ' · Aucun GPU Vulkan détecté · CPU')
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError,
                tarfile.TarError, zipfile.BadZipFile) as exc:
            if interrupted:
                raise
            progress(f'{label} · Vulkan indisponible · {str(exc)[:180]} · repli CPU')
    attempts.append((None, config, config['backend'].upper()))
    for binary, recipe, backend in attempts:
        progress('')
        automatic_gpu = binary is not None
        if not automatic_gpu:
            with provision.locked(root, progress):
                binary = provision.cpp_engine(root, spec, progress)
        progress(f'{label} · Chargement · {backend}')
        with tempfile.TemporaryDirectory() as folder:
            # Extra command-line flags are restricted to our own portable binary.
            trace = None
            if automatic_gpu and recipe['family'] in ('bs_roformer', 'mel_band_roformer', 'dbs'):
                trace = Path(folder)/'separation.log'
            monitor = SplitMonitor(label, progress, trace, recipe['family'], len(audio))
            attempt = dict(recipe, _split_monitor=monitor, _split_portable=automatic_gpu)
            if trace:
                attempt['_det_log'] = str(trace)
            stems, error = call(progress, _split_attempt, attempt, binary, audio, folder, monitor=monitor)
            monitor()
        if error is None:
            progress(f'{label} · {backend} · {len(stems)} pistes calculées')
            return stems
        if not automatic_gpu:
            raise error
        progress(f'{label} · Échec {backend} · {str(error)[:180]} · repli CPU')
