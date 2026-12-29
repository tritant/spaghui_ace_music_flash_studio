"""Dettato transcription and progress reporting."""
from http.client import HTTPException
import math
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import time
import zipfile

from . import audiocpp, cpp_runtime, provision


class Counter:
    """Read completed two-window forwards. Never report from the worker thread."""
    stages = {b'tuning_ms': 'Accordage', b'transcriber_ms': 'Notes',
              b'evidence_ms': 'Correction', b'grouping_ms': 'Instruments',
              b'drums_ms': 'Batterie', b'transcribe_ms': 'Transcription terminée'}

    def __init__(self, path, seconds, config, progress):
        self.path, self.report = path, progress
        hop = (config.get('session_options') or {}).get('dettato.window_hop_sec', 2)
        # 4 seconds of left padding. Fine tuning may slightly change sample count.
        self.total = math.ceil((seconds + 4) / (8 if str(hop) == '4' else 4))
        self.done = self.offset = 0
        self.last = self.start = time.monotonic()

    def __call__(self):
        try:
            with self.path.open('rb') as src:
                src.seek(self.offset)
                buf = src.read(256 * 1024)
        except OSError:
            buf = b''
        lines = buf[:buf.rfind(b'\n')+1]
        self.offset += len(lines)
        now = time.monotonic()
        for key in re.findall(rb'(?m)^\[TIMING [^\n]*?\] dettato\.([\w.]+) ', lines):
            if key == b'transcriber.forward_ms':
                self.done += 1
                self.report('Dettato · Analyse', self.done, max(self.done, self.total))
            elif key in self.stages:
                self.report('Dettato · '+self.stages[key])
            else:
                continue
            self.last = now
        if now - self.last >= 20:
            self.report(f'Dettato · En cours · {now-self.start:.0f} s écoulées')
            self.last = now


def _attempt(config, binary, audio, folder, started):
    # Only worker failures are eligible for a retry, never a cancelled checkpoint.
    try:
        data = audiocpp.transcribe(config, binary, audio, folder, started)
        if not data.startswith(b'MThd'):
            raise ValueError('Réponse MIDI invalide.')
        return data, None
    except (OSError, RuntimeError, ValueError, KeyError, HTTPException) as error:
        return None, error


def transcribe(root, audio, progress, call):
    config, _ = provision.tool(root, 'midi', 'dettato', progress, defer_engine=True)
    spec = provision.CATALOG['tools']['dettato']['spec']
    platform = cpp_runtime.managed_platform()
    available = getattr(os, 'process_cpu_count', os.cpu_count)() or 4
    threads = min(8, max(1, available - 1))
    managed = (platform in provision.CATALOG['dettato_engines'] and
               config['family'] == 'dettato' and config['backend'] == 'cpu')
    portable = None
    device = None
    if managed:
        try:
            portable = cpp_runtime.portable(root, platform, progress)
            if os.environ.get('ACE_DETTATO_DEVICE', 'auto').lower() != 'cpu':
                progress('Dettato · Détection GPU')
                device = cpp_runtime.gpu(portable)
                if not device:
                    progress('Dettato · Aucun GPU Vulkan détecté · CPU')
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError,
                tarfile.TarError, zipfile.BadZipFile) as exc:
            progress('')
            progress(f'Dettato · Vulkan indisponible · {str(exc)[:180]} · repli CPU')
    attempts = []
    if device:
        label = device.get('description') or device.get('name') or device['index']
        attempts.append((portable, dict(backend='vulkan', _gpu_device=device['index']), f'Vulkan · {label}'))
    if portable:
        attempts.append((portable, dict(backend='cpu', _det_optimized=True), 'CPU optimisé'))
    attempts.append((None, {}, config['backend'].upper()))
    for binary, options, backend in attempts:
        progress('')
        if binary is None:
            with provision.locked(root, progress):
                binary = provision.cpp_engine(root, spec, progress)
        seconds = len(audio)/48000
        progress(f'Dettato · Chargement · {backend} · {threads} threads · {seconds:.1f} s audio')
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder)/'timing.log'
            cfg = dict(config, **options)
            cfg.update(_det_log=str(trace), _det_threads=threads)
            monitor = Counter(trace, seconds, cfg, progress)
            data, error = call(progress, _attempt, cfg, binary, audio, folder, monitor=monitor)
            monitor()
            if error is None:
                progress(f'Dettato · Écriture MIDI · {backend} · {time.monotonic()-monitor.start:.2f} s')
                return data
            if not options:
                raise error
            progress(f'Dettato · Échec {backend} · {str(error)[:180]} · repli CPU')
